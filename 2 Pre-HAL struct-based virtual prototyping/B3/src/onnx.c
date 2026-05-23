/*
 * Alofen v0.3.0 - ONNX Model Loader
 *
 * Reads .onnx protobuf files WITHOUT external protobuf library.
 * Implements a minimal protobuf wire-format parser that extracts:
 *   - Model graph structure (nodes, inputs, outputs)
 *   - Tensor weights (initializers)
 *   - Node attributes (kernel_shape, strides, pads, etc.)
 *
 * Supports common ONNX ops: Conv, Relu, MaxPool, AveragePool,
 * GlobalAveragePool, BatchNormalization, Gemm, MatMul, Add,
 * Reshape, Flatten, Concat, Softmax, Sigmoid, Tanh, Clip, Mul.
 */

#include "alofen.h"

/* ============================================================
 *  Minimal Protobuf Wire Format Reader
 *
 *  Protobuf wire types:
 *    0 = varint, 1 = 64-bit, 2 = length-delimited, 5 = 32-bit
 * ============================================================ */

typedef struct {
    const uint8_t* data;
    size_t pos;
    size_t len;
} PbReader;

static uint64_t pb_varint(PbReader* r) {
    uint64_t val = 0;
    int shift = 0;
    while (r->pos < r->len) {
        uint8_t b = r->data[r->pos++];
        val |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
    }
    return val;
}

static void pb_skip(PbReader* r, int wire_type) {
    switch (wire_type) {
        case 0: pb_varint(r); break;
        case 1: r->pos += 8; break;
        case 2: { uint64_t len = pb_varint(r); r->pos += len; break; }
        case 5: r->pos += 4; break;
    }
}

/* Read a sub-message (length-delimited field) */
static PbReader pb_submessage(PbReader* r) {
    uint64_t len = pb_varint(r);
    PbReader sub = { r->data + r->pos, 0, (size_t)len };
    r->pos += len;
    return sub;
}

/* Read bytes/string field */
static void pb_bytes(PbReader* r, const uint8_t** out, size_t* out_len) {
    uint64_t len = pb_varint(r);
    *out = r->data + r->pos;
    *out_len = (size_t)len;
    r->pos += len;
}

/* ============================================================
 *  ONNX Protobuf Field Numbers
 *
 *  From onnx.proto3:
 *    ModelProto.graph = field 7
 *    GraphProto.node = field 1
 *    GraphProto.initializer = field 5
 *    GraphProto.input = field 11
 *    GraphProto.output = field 12
 *    NodeProto.input = field 1
 *    NodeProto.output = field 2
 *    NodeProto.name = field 3
 *    NodeProto.op_type = field 4
 *    NodeProto.attribute = field 5
 *    AttributeProto.name = field 1
 *    AttributeProto.type = field 20
 *    AttributeProto.f = field 4 (float)
 *    AttributeProto.i = field 3 (int)
 *    AttributeProto.ints = field 7
 *    AttributeProto.floats = field 6
 *    TensorProto.dims = field 1
 *    TensorProto.data_type = field 2
 *    TensorProto.float_data = field 4
 *    TensorProto.raw_data = field 13
 *    TensorProto.name = field 8
 * ============================================================ */

/* ONNX data types */
#define ONNX_FLOAT  1
#define ONNX_INT64  7
#define ONNX_INT32  6
#define ONNX_INT8   3

/* Temporary storage for parsing */
#define MAX_STR 128
#define MAX_INTS 16

typedef struct {
    char name[MAX_STR];
    int type;  /* AttributeProto.AttributeType */
    float f;
    int64_t i;
    int64_t ints[MAX_INTS];
    int num_ints;
} OnnxAttr;

typedef struct {
    char name[MAX_STR];
    char op_type[MAX_STR];
    char inputs[ALO_MAX_NODE_IO][MAX_STR];
    char outputs[ALO_MAX_NODE_IO][MAX_STR];
    int num_inputs, num_outputs;
    OnnxAttr attrs[16];
    int num_attrs;
} OnnxNode;

/* ============================================================
 *  Parse ONNX TensorProto -> AloTensor
 * ============================================================ */

static AloTensor* parse_tensor(PbReader* r) {
    int shape[ALO_MAX_DIMS] = {0};
    int ndim = 0;
    int data_type = ONNX_FLOAT;
    const uint8_t* raw_data = NULL;
    size_t raw_len = 0;
    const uint8_t* float_data_ptr = NULL;
    size_t float_data_len = 0;
    char name[MAX_STR] = {0};

    /* Temp storage for packed float_data */
    float temp_floats[65536];
    int num_temp_floats = 0;

    while (r->pos < r->len) {
        uint64_t tag = pb_varint(r);
        int field = tag >> 3;
        int wtype = tag & 7;

        switch (field) {
        case 1: /* dims (repeated int64, can be packed) */
            if (wtype == 0) {
                if (ndim < ALO_MAX_DIMS) shape[ndim++] = (int)pb_varint(r);
            } else if (wtype == 2) {
                PbReader sub = pb_submessage(r);
                while (sub.pos < sub.len && ndim < ALO_MAX_DIMS)
                    shape[ndim++] = (int)pb_varint(&sub);
            } else pb_skip(r, wtype);
            break;
        case 2: /* data_type */
            data_type = (int)pb_varint(r);
            break;
        case 4: /* float_data (repeated float, packed) */
            if (wtype == 2) {
                pb_bytes(r, &float_data_ptr, &float_data_len);
            } else if (wtype == 5) {
                /* individual float */
                if (num_temp_floats < 65536) {
                    memcpy(&temp_floats[num_temp_floats], r->data + r->pos, 4);
                    num_temp_floats++;
                }
                r->pos += 4;
            } else pb_skip(r, wtype);
            break;
        case 8: /* name */
            if (wtype == 2) {
                const uint8_t* s; size_t slen;
                pb_bytes(r, &s, &slen);
                if (slen >= MAX_STR) slen = MAX_STR - 1;
                memcpy(name, s, slen);
                name[slen] = 0;
            } else pb_skip(r, wtype);
            break;
        case 13: /* raw_data */
            pb_bytes(r, &raw_data, &raw_len);
            break;
        default:
            pb_skip(r, wtype);
            break;
        }
    }

    /* Handle scalar (no dims) */
    if (ndim == 0) { shape[0] = 1; ndim = 1; }

    /* Create tensor */
    size_t total = 1;
    for (int i = 0; i < ndim; i++) total *= shape[i];
    if (total == 0) return NULL;

    AloTensor* t = (AloTensor*)calloc(1, sizeof(AloTensor));
    t->ndim = ndim;
    t->size = total;
    memcpy(t->shape, shape, ndim * sizeof(int));
    t->strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
        t->strides[i] = t->strides[i + 1] * t->shape[i + 1];
    t->dtype = ALO_FLOAT32;
    t->data = (float*)calloc(total, sizeof(float));
    t->ref_count = 1;

    /* Fill data */
    if (data_type == ONNX_FLOAT) {
        if (raw_data && raw_len >= total * 4) {
            memcpy(t->data, raw_data, total * sizeof(float));
        } else if (float_data_ptr && float_data_len >= total * 4) {
            memcpy(t->data, float_data_ptr, total * sizeof(float));
        } else if (num_temp_floats > 0) {
            size_t copy = num_temp_floats < (int)total ? num_temp_floats : total;
            memcpy(t->data, temp_floats, copy * sizeof(float));
        }
    } else if (data_type == ONNX_INT64 && raw_data) {
        /* Convert int64 to float (for reshape shapes etc.) */
        for (size_t i = 0; i < total && (i + 1) * 8 <= raw_len; i++) {
            int64_t v;
            memcpy(&v, raw_data + i * 8, 8);
            t->data[i] = (float)v;
        }
    }

    return t;
}

/* ============================================================
 *  Parse attribute
 * ============================================================ */

static void parse_attribute(PbReader* r, OnnxAttr* attr) {
    memset(attr, 0, sizeof(OnnxAttr));
    while (r->pos < r->len) {
        uint64_t tag = pb_varint(r);
        int field = tag >> 3;
        int wtype = tag & 7;

        switch (field) {
        case 1: { /* name */
            const uint8_t* s; size_t slen;
            pb_bytes(r, &s, &slen);
            if (slen >= MAX_STR) slen = MAX_STR - 1;
            memcpy(attr->name, s, slen);
            break;
        }
        case 2: /* f (float) — field 4 in actual proto, but wire order varies */
        case 4: /* f */
            if (wtype == 5) {
                memcpy(&attr->f, r->data + r->pos, 4);
                r->pos += 4;
            } else if (wtype == 0) {
                attr->i = (int64_t)pb_varint(r);
            } else pb_skip(r, wtype);
            break;
        case 3: /* i (int) */
            attr->i = (int64_t)pb_varint(r);
            break;
        case 7: /* ints (repeated int64) */
            if (wtype == 2) {
                PbReader sub = pb_submessage(r);
                while (sub.pos < sub.len && attr->num_ints < MAX_INTS)
                    attr->ints[attr->num_ints++] = (int64_t)pb_varint(&sub);
            } else if (wtype == 0) {
                if (attr->num_ints < MAX_INTS)
                    attr->ints[attr->num_ints++] = (int64_t)pb_varint(r);
            } else pb_skip(r, wtype);
            break;
        case 20: /* type */
            attr->type = (int)pb_varint(r);
            break;
        default:
            pb_skip(r, wtype);
            break;
        }
    }
}

/* ============================================================
 *  Parse NodeProto
 * ============================================================ */

static void parse_node(PbReader* r, OnnxNode* node) {
    memset(node, 0, sizeof(OnnxNode));
    while (r->pos < r->len) {
        uint64_t tag = pb_varint(r);
        int field = tag >> 3;
        int wtype = tag & 7;

        switch (field) {
        case 1: { /* input */
            const uint8_t* s; size_t slen;
            pb_bytes(r, &s, &slen);
            if (node->num_inputs < ALO_MAX_NODE_IO) {
                if (slen >= MAX_STR) slen = MAX_STR - 1;
                memcpy(node->inputs[node->num_inputs], s, slen);
                node->num_inputs++;
            }
            break;
        }
        case 2: { /* output */
            const uint8_t* s; size_t slen;
            pb_bytes(r, &s, &slen);
            if (node->num_outputs < ALO_MAX_NODE_IO) {
                if (slen >= MAX_STR) slen = MAX_STR - 1;
                memcpy(node->outputs[node->num_outputs], s, slen);
                node->num_outputs++;
            }
            break;
        }
        case 3: { /* name */
            const uint8_t* s; size_t slen;
            pb_bytes(r, &s, &slen);
            if (slen >= MAX_STR) slen = MAX_STR - 1;
            memcpy(node->name, s, slen);
            break;
        }
        case 4: { /* op_type */
            const uint8_t* s; size_t slen;
            pb_bytes(r, &s, &slen);
            if (slen >= MAX_STR) slen = MAX_STR - 1;
            memcpy(node->op_type, s, slen);
            break;
        }
        case 5: { /* attribute */
            PbReader sub = pb_submessage(r);
            if (node->num_attrs < 16)
                parse_attribute(&sub, &node->attrs[node->num_attrs++]);
            break;
        }
        default:
            pb_skip(r, wtype);
            break;
        }
    }
}

/* ============================================================
 *  Helper: find attribute by name
 * ============================================================ */

static OnnxAttr* find_attr(OnnxNode* node, const char* name) {
    for (int i = 0; i < node->num_attrs; i++) {
        if (strcmp(node->attrs[i].name, name) == 0)
            return &node->attrs[i];
    }
    return NULL;
}

static int attr_int(OnnxNode* node, const char* name, int def) {
    OnnxAttr* a = find_attr(node, name);
    return a ? (int)a->i : def;
}

static void attr_ints(OnnxNode* node, const char* name, int* out, int max, int def) {
    OnnxAttr* a = find_attr(node, name);
    if (a && a->num_ints > 0) {
        for (int i = 0; i < max && i < a->num_ints; i++)
            out[i] = (int)a->ints[i];
    } else {
        for (int i = 0; i < max; i++) out[i] = def;
    }
}

/* ============================================================
 *  Map ONNX op_type to AloNodeType
 * ============================================================ */

static AloNodeType map_op(const char* op) {
    if (strcmp(op, "Conv") == 0)                  return ALO_NODE_CONV2D;
    if (strcmp(op, "Relu") == 0)                  return ALO_NODE_RELU;
    if (strcmp(op, "MaxPool") == 0)               return ALO_NODE_MAXPOOL;
    if (strcmp(op, "AveragePool") == 0)           return ALO_NODE_AVGPOOL;
    if (strcmp(op, "GlobalAveragePool") == 0)     return ALO_NODE_GLOBAL_AVGPOOL;
    if (strcmp(op, "BatchNormalization") == 0)     return ALO_NODE_BATCHNORM;
    if (strcmp(op, "Gemm") == 0)                  return ALO_NODE_LINEAR;
    if (strcmp(op, "MatMul") == 0)                return ALO_NODE_MATMUL;
    if (strcmp(op, "Add") == 0)                   return ALO_NODE_ADD;
    if (strcmp(op, "Reshape") == 0)               return ALO_NODE_RESHAPE;
    if (strcmp(op, "Flatten") == 0)               return ALO_NODE_FLATTEN;
    if (strcmp(op, "Concat") == 0)                return ALO_NODE_CONCAT;
    if (strcmp(op, "Softmax") == 0)               return ALO_NODE_SOFTMAX;
    if (strcmp(op, "Sigmoid") == 0)               return ALO_NODE_SIGMOID;
    if (strcmp(op, "Tanh") == 0)                  return ALO_NODE_TANH;
    if (strcmp(op, "Transpose") == 0)             return ALO_NODE_TRANSPOSE;
    if (strcmp(op, "Clip") == 0)                  return ALO_NODE_CLIP;
    if (strcmp(op, "Mul") == 0)                   return ALO_NODE_MUL;
    if (strcmp(op, "Div") == 0)                   return ALO_NODE_DIV;
    return ALO_NODE_UNKNOWN;
}

/* ============================================================
 *  Helper: ensure tensor name exists in graph, create placeholder
 * ============================================================ */

static int ensure_tensor(AloGraph* g, const char* name) {
    if (!name || name[0] == 0) return -1;
    int id = alo_graph_find_tensor(g, name);
    if (id >= 0) return id;
    /* Create placeholder (will be filled by initializer or runtime) */
    return alo_graph_add_tensor(g, name, NULL);
}

/* ============================================================
 *  Main ONNX Loader
 * ============================================================ */

AloGraph* alo_load_onnx(const char* filepath) {
    /* Read file */
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "[alofen] cannot open ONNX file: %s\n", filepath);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    uint8_t* buf = (uint8_t*)malloc(fsize);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, fsize, f);
    fclose(f);

    printf("[alofen] loading ONNX: %s (%ld bytes)\n", filepath, fsize);

    AloGraph* graph = alo_graph_create();
    PbReader model_r = { buf, 0, (size_t)fsize };

    /* Parse ModelProto — find graph (field 7) */
    PbReader graph_r = {0};
    int found_graph = 0;

    while (model_r.pos < model_r.len) {
        uint64_t tag = pb_varint(&model_r);
        int field = tag >> 3;
        int wtype = tag & 7;

        if (field == 7 && wtype == 2) {
            graph_r = pb_submessage(&model_r);
            found_graph = 1;
        } else {
            pb_skip(&model_r, wtype);
        }
    }

    if (!found_graph) {
        fprintf(stderr, "[alofen] no graph found in ONNX file\n");
        free(buf);
        alo_graph_destroy(graph);
        return NULL;
    }

    /* Parse GraphProto */
    /* First pass: collect initializers (weights) */
    PbReader graph_copy = graph_r;  /* save position for second pass */

    /* Temp storage for nodes */
    OnnxNode onnx_nodes[ALO_MAX_GRAPH_NODES];
    int num_onnx_nodes = 0;

    /* Graph input/output names */
    char graph_input_names[8][MAX_STR] = {{0}};
    char graph_output_names[8][MAX_STR] = {{0}};
    int num_graph_inputs = 0, num_graph_outputs = 0;

    while (graph_r.pos < graph_r.len) {
        uint64_t tag = pb_varint(&graph_r);
        int field = tag >> 3;
        int wtype = tag & 7;

        switch (field) {
        case 1: { /* node */
            PbReader sub = pb_submessage(&graph_r);
            if (num_onnx_nodes < ALO_MAX_GRAPH_NODES)
                parse_node(&sub, &onnx_nodes[num_onnx_nodes++]);
            break;
        }
        case 5: { /* initializer (TensorProto) */
            PbReader sub = pb_submessage(&graph_r);
            /* Need to extract name first, then parse tensor */
            PbReader sub_copy = sub;
            char tname[MAX_STR] = {0};
            /* Quick scan for name field (8) */
            while (sub_copy.pos < sub_copy.len) {
                uint64_t t2 = pb_varint(&sub_copy);
                int f2 = t2 >> 3, w2 = t2 & 7;
                if (f2 == 8 && w2 == 2) {
                    const uint8_t* s; size_t slen;
                    pb_bytes(&sub_copy, &s, &slen);
                    if (slen >= MAX_STR) slen = MAX_STR - 1;
                    memcpy(tname, s, slen);
                    break;
                } else {
                    pb_skip(&sub_copy, w2);
                }
            }
            AloTensor* t = parse_tensor(&sub);
            if (t && tname[0]) {
                alo_graph_add_tensor(graph, tname, t);
            }
            break;
        }
        case 11: { /* input (ValueInfoProto) */
            PbReader sub = pb_submessage(&graph_r);
            /* Extract name (field 1) */
            while (sub.pos < sub.len) {
                uint64_t t2 = pb_varint(&sub);
                int f2 = t2 >> 3, w2 = t2 & 7;
                if (f2 == 1 && w2 == 2) {
                    const uint8_t* s; size_t slen;
                    pb_bytes(&sub, &s, &slen);
                    if (num_graph_inputs < 8) {
                        if (slen >= MAX_STR) slen = MAX_STR - 1;
                        memcpy(graph_input_names[num_graph_inputs++], s, slen);
                    }
                    break;
                } else {
                    pb_skip(&sub, w2);
                }
            }
            break;
        }
        case 12: { /* output */
            PbReader sub = pb_submessage(&graph_r);
            while (sub.pos < sub.len) {
                uint64_t t2 = pb_varint(&sub);
                int f2 = t2 >> 3, w2 = t2 & 7;
                if (f2 == 1 && w2 == 2) {
                    const uint8_t* s; size_t slen;
                    pb_bytes(&sub, &s, &slen);
                    if (num_graph_outputs < 8) {
                        if (slen >= MAX_STR) slen = MAX_STR - 1;
                        memcpy(graph_output_names[num_graph_outputs++], s, slen);
                    }
                    break;
                } else {
                    pb_skip(&sub, w2);
                }
            }
            break;
        }
        default:
            pb_skip(&graph_r, wtype);
            break;
        }
    }

    /* Set graph input/output IDs */
    /* The first graph input that is NOT an initializer is the real input */
    graph->num_inputs = 0;
    for (int i = 0; i < num_graph_inputs && graph->num_inputs < 8; i++) {
        int tid = alo_graph_find_tensor(graph, graph_input_names[i]);
        if (tid < 0) {
            /* Not an initializer — this is a real input */
            tid = ensure_tensor(graph, graph_input_names[i]);
            graph->input_ids[graph->num_inputs++] = tid;
        }
    }

    graph->num_outputs = 0;
    for (int i = 0; i < num_graph_outputs && graph->num_outputs < 8; i++) {
        int tid = ensure_tensor(graph, graph_output_names[i]);
        graph->output_ids[graph->num_outputs++] = tid;
    }

    /* Convert ONNX nodes to AloGraphNodes */
    for (int i = 0; i < num_onnx_nodes; i++) {
        OnnxNode* on = &onnx_nodes[i];
        AloGraphNode gn;
        memset(&gn, 0, sizeof(gn));

        gn.type = map_op(on->op_type);
        strncpy(gn.name, on->name[0] ? on->name : on->op_type, 63);

        /* Map inputs/outputs to tensor IDs */
        gn.num_inputs = on->num_inputs;
        for (int j = 0; j < on->num_inputs; j++)
            gn.input_ids[j] = ensure_tensor(graph, on->inputs[j]);

        gn.num_outputs = on->num_outputs;
        for (int j = 0; j < on->num_outputs; j++)
            gn.output_ids[j] = ensure_tensor(graph, on->outputs[j]);

        /* Parse attributes based on op type */
        switch (gn.type) {
        case ALO_NODE_CONV2D: {
            int ks[2] = {1, 1};
            attr_ints(on, "kernel_shape", ks, 2, 1);
            gn.kernel_h = ks[0]; gn.kernel_w = ks[1];

            int st[2] = {1, 1};
            attr_ints(on, "strides", st, 2, 1);
            gn.stride_h = st[0]; gn.stride_w = st[1];

            int pa[4] = {0, 0, 0, 0};
            attr_ints(on, "pads", pa, 4, 0);
            gn.pad_h = pa[0]; gn.pad_w = pa[1];

            gn.groups = attr_int(on, "group", 1);
            break;
        }
        case ALO_NODE_MAXPOOL:
        case ALO_NODE_AVGPOOL: {
            int ks[2] = {2, 2};
            attr_ints(on, "kernel_shape", ks, 2, 2);
            gn.kernel_h = ks[0]; gn.kernel_w = ks[1];

            int st[2] = {2, 2};
            attr_ints(on, "strides", st, 2, 2);
            gn.stride_h = st[0]; gn.stride_w = st[1];

            int pa[4] = {0, 0, 0, 0};
            attr_ints(on, "pads", pa, 4, 0);
            gn.pad_h = pa[0]; gn.pad_w = pa[1];
            break;
        }
        case ALO_NODE_BATCHNORM:
            gn.epsilon = 1e-5f;
            { OnnxAttr* a = find_attr(on, "epsilon");
              if (a) gn.epsilon = a->f > 0 ? a->f : 1e-5f; }
            break;
        case ALO_NODE_CONCAT:
            gn.axis = attr_int(on, "axis", 1);
            break;
        case ALO_NODE_FLATTEN:
            gn.axis = attr_int(on, "axis", 1);
            break;
        case ALO_NODE_CLIP: {
            OnnxAttr* a_min = find_attr(on, "min");
            OnnxAttr* a_max = find_attr(on, "max");
            gn.clip_min = a_min ? a_min->f : -3.4e38f;
            gn.clip_max = a_max ? a_max->f : 3.4e38f;
            break;
        }
        case ALO_NODE_RESHAPE:
            /* Shape comes from second input tensor */
            break;
        default:
            break;
        }

        alo_graph_add_node(graph, &gn);
    }

    printf("[alofen] loaded: %d nodes, %d tensors, %d inputs, %d outputs\n",
           graph->num_nodes, graph->num_tensors,
           graph->num_inputs, graph->num_outputs);

    free(buf);
    return graph;
}
