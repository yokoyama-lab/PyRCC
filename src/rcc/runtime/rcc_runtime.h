#ifndef RCC_RUNTIME_H
#define RCC_RUNTIME_H

#include <stddef.h>
#include <stdlib.h>

typedef struct RCCIntStack {
    int* data;
    size_t size;
    size_t capacity;
} RCCIntStack;

typedef struct RCCValueStack {
    double* data;
    size_t size;
    size_t capacity;
} RCCValueStack;

typedef struct RCCHistory {
    RCCValueStack value_log;
    RCCIntStack branch_log;
    RCCIntStack loop_log;
} RCCHistory;

static inline void rcc_value_stack_reserve(RCCValueStack* stack, size_t needed) {
    if (stack->capacity >= needed) {
        return;
    }
    size_t next_capacity = stack->capacity == 0 ? 4 : stack->capacity;
    while (next_capacity < needed) {
        next_capacity *= 2;
    }
    double* next_data = (double*)realloc(stack->data, next_capacity * sizeof(double));
    if (next_data == NULL) {
        abort();
    }
    stack->data = next_data;
    stack->capacity = next_capacity;
}

static inline void rcc_stack_reserve(RCCIntStack* stack, size_t needed) {
    if (stack->capacity >= needed) {
        return;
    }
    size_t next_capacity = stack->capacity == 0 ? 4 : stack->capacity;
    while (next_capacity < needed) {
        next_capacity *= 2;
    }
    int* next_data = (int*)realloc(stack->data, next_capacity * sizeof(int));
    if (next_data == NULL) {
        abort();
    }
    stack->data = next_data;
    stack->capacity = next_capacity;
}

static inline void rcc_stack_push(RCCIntStack* stack, int value) {
    rcc_stack_reserve(stack, stack->size + 1);
    stack->data[stack->size] = value;
    stack->size += 1;
}

static inline void rcc_value_stack_push(RCCValueStack* stack, double value) {
    rcc_value_stack_reserve(stack, stack->size + 1);
    stack->data[stack->size] = value;
    stack->size += 1;
}

static inline int rcc_stack_pop(RCCIntStack* stack) {
    if (stack->size == 0) {
        abort();
    }
    stack->size -= 1;
    return stack->data[stack->size];
}

static inline double rcc_value_stack_pop(RCCValueStack* stack) {
    if (stack->size == 0) {
        abort();
    }
    stack->size -= 1;
    return stack->data[stack->size];
}

static inline void rcc_history_init(RCCHistory* hist) {
    hist->value_log.data = NULL;
    hist->value_log.size = 0;
    hist->value_log.capacity = 0;
    hist->branch_log.data = NULL;
    hist->branch_log.size = 0;
    hist->branch_log.capacity = 0;
    hist->loop_log.data = NULL;
    hist->loop_log.size = 0;
    hist->loop_log.capacity = 0;
}

static inline void rcc_history_free(RCCHistory* hist) {
    free(hist->value_log.data);
    free(hist->branch_log.data);
    free(hist->loop_log.data);
    rcc_history_init(hist);
}

static inline void rcc_push_value(RCCHistory* hist, double value) {
    rcc_value_stack_push(&hist->value_log, value);
}

static inline double rcc_pop_value(RCCHistory* hist) {
    return rcc_value_stack_pop(&hist->value_log);
}

static inline void rcc_push_branch(RCCHistory* hist, int taken) {
    rcc_stack_push(&hist->branch_log, taken);
}

static inline int rcc_pop_branch(RCCHistory* hist) {
    return rcc_stack_pop(&hist->branch_log);
}

static inline void rcc_push_loop(RCCHistory* hist, int count) {
    rcc_stack_push(&hist->loop_log, count);
}

static inline int rcc_pop_loop(RCCHistory* hist) {
    return rcc_stack_pop(&hist->loop_log);
}

#endif
