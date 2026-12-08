
#include <string.h>

#define MAX_OPS 1024
#define MAX_EDGES (3 * MAX_OPS + 16)

typedef struct {
    int n_ops;
    int n_machines;
    int n_tools;
    int n_active;
    const int *machine_of;
    const int *tool_of;
    const int *job_prev;
    const int *active;
    const double *dur;
    const int *m_flat;
    const int *m_off;
    const int *t_flat;
    const int *t_off;
    const double *loading;
    const double *unloading;
    const double *travel;
} KernelCtx;


typedef struct {
    int incoming[MAX_OPS];
    int machine_prev[MAX_OPS];
    int tool_prev[MAX_OPS];
    int head[MAX_OPS];
    int edge_to[MAX_EDGES];
    int edge_next[MAX_EDGES];
    double edge_lag[MAX_EDGES];
    double starts[MAX_OPS];
    int active_flag[MAX_OPS];
    int heap[MAX_OPS];
    int used;
} Scratch;

static Scratch scratch;

static int heap_push(int *heap, int size, int value) {
    int i = size;
    heap[size] = value;
    while (i > 0) {
        int parent = (i - 1) >> 1;
        if (heap[parent] <= heap[i]) break;
        int tmp = heap[parent];
        heap[parent] = heap[i];
        heap[i] = tmp;
        i = parent;
    }
    return size + 1;
}

static int heap_pop(int *heap, int *size) {
    int top = heap[0];
    int n = --(*size);
    heap[0] = heap[n];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && heap[l] < heap[m]) m = l;
        if (r < n && heap[r] < heap[m]) m = r;
        if (m == i) break;
        int tmp = heap[i];
        heap[i] = heap[m];
        heap[m] = tmp;
        i = m;
    }
    return top;
}

static void add_edge(int from, int to, double lag) {
    int i = scratch.used++;
    scratch.edge_to[i] = to;
    scratch.edge_lag[i] = lag;
    scratch.edge_next[i] = scratch.head[from];
    scratch.head[from] = i;
}


int schedule_score(const KernelCtx *ctx, int op, int ins_m, int ins_mpos,
                   int ins_t, int ins_tpos, double *out) {
    int n_ops = ctx->n_ops;
    int n_active = ctx->n_active;
    int n_machines = ctx->n_machines;
    int n_tools = ctx->n_tools;
    const int *active = ctx->active;
    const int *machine_of = ctx->machine_of;
    const int *tool_of = ctx->tool_of;
    const double *dur = ctx->dur;
    const int *job_prev = ctx->job_prev;
    const int *m_flat = ctx->m_flat;
    const int *m_off = ctx->m_off;
    const int *t_flat = ctx->t_flat;
    const int *t_off = ctx->t_off;
    const double *loading = ctx->loading;
    const double *unloading = ctx->unloading;
    const double *travel = ctx->travel;

    double *starts = scratch.starts;
    int *incoming = scratch.incoming;
    int *machine_prev = scratch.machine_prev;
    int *tool_prev = scratch.tool_prev;
    int *head = scratch.head;

    if (n_ops > MAX_OPS) return -1;

    memset(incoming, 0, sizeof(int) * n_ops);
    memset(starts, 0, sizeof(double) * n_ops);
    memset(scratch.active_flag, 0, sizeof(int) * n_ops);
    for (int i = 0; i < n_active; i++) scratch.active_flag[active[i]] = 1;
    for (int i = 0; i < n_ops; i++) head[i] = -1;
    scratch.used = 0;


    for (int t = 0; t < n_tools; t++) {
        int begin = t_off[t], len = t_off[t + 1] - begin;
        int total = len + (t == ins_t ? 1 : 0);
        int previous = -1;
        for (int j = 0; j < total; j++) {
            int cur;
            if (t == ins_t && j == ins_tpos) cur = op;
            else cur = t_flat[begin + j - ((t == ins_t && j > ins_tpos) ? 1 : 0)];
            tool_prev[cur] = previous;
            previous = cur;
        }
    }


    for (int m = 0; m < n_machines; m++) {
        int begin = m_off[m], len = m_off[m + 1] - begin;
        int total = len + (m == ins_m ? 1 : 0);
        int previous = -1;
        for (int j = 0; j < total; j++) {
            int cur;
            if (m == ins_m && j == ins_mpos) cur = op;
            else cur = m_flat[begin + j - ((m == ins_m && j > ins_mpos) ? 1 : 0)];
            int tool = tool_of[cur];
            machine_prev[cur] = previous;
            if (previous < 0) {
                double base = loading[m * n_tools + tool];
                if (base > starts[cur]) starts[cur] = base;
            } else {
                int previous_tool = tool_of[previous];
                int continuous = (previous_tool == tool) && (tool_prev[cur] == previous);
                double setup = continuous ? 0.0
                    : unloading[m * n_tools + previous_tool] + loading[m * n_tools + tool];
                add_edge(previous, cur, dur[previous] + setup);
                incoming[cur] += 1;
            }
            previous = cur;
        }
    }


    for (int t = 0; t < n_tools; t++) {
        int begin = t_off[t], len = t_off[t + 1] - begin;
        int total = len + (t == ins_t ? 1 : 0);
        int previous = -1;
        for (int j = 0; j < total; j++) {
            int cur;
            if (t == ins_t && j == ins_tpos) cur = op;
            else cur = t_flat[begin + j - ((t == ins_t && j > ins_tpos) ? 1 : 0)];
            int machine = machine_of[cur];
            if (previous < 0) {
                double base = travel[machine + 1] + loading[machine * n_tools + t];
                if (base > starts[cur]) starts[cur] = base;
            } else {
                int previous_machine = machine_of[previous];
                int continuous = (previous_machine == machine) && (machine_prev[cur] == previous);
                double lag;
                if (continuous) {
                    lag = dur[previous];
                } else {
                    lag = dur[previous]
                        + unloading[previous_machine * n_tools + t]
                        + travel[(previous_machine + 1) * (n_machines + 1) + (machine + 1)]
                        + loading[machine * n_tools + t];
                }
                add_edge(previous, cur, lag);
                incoming[cur] += 1;
            }
            previous = cur;
        }
    }


    for (int i = 0; i < n_active; i++) {
        int cur = active[i];
        int previous = job_prev[cur];
        if (previous >= 0 && scratch.active_flag[previous]) {
            add_edge(previous, cur, dur[previous]);
            incoming[cur] += 1;
        }
    }


    int *heap = scratch.heap;
    int heap_size = 0;
    for (int i = 0; i < n_active; i++) {
        int node = active[i];
        if (incoming[node] == 0) heap_size = heap_push(heap, heap_size, node);
    }
    int visited = 0;
    while (heap_size > 0) {
        int node = heap_pop(heap, &heap_size);
        visited++;
        for (int e = head[node]; e >= 0; e = scratch.edge_next[e]) {
            int nxt = scratch.edge_to[e];
            double candidate = starts[node] + scratch.edge_lag[e];
            if (candidate > starts[nxt] + 1e-10) starts[nxt] = candidate;
            if (--incoming[nxt] == 0) heap_size = heap_push(heap, heap_size, nxt);
        }
    }
    if (visited != n_active) return 0;

    double makespan = 0.0;
    for (int i = 0; i < n_active; i++) {
        int node = active[i];
        double finish = starts[node] + dur[node];
        if (finish > makespan) makespan = finish;
    }
    double total = 0.0;
    for (int i = 0; i < n_ops; i++) total += starts[i];

    out[0] = starts[op];
    out[1] = makespan;
    out[2] = total;
    return 1;
}
