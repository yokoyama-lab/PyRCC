#include "rcc_runtime.h"



typedef struct StepState {
    int x;
    int y;
    int __rcc_loop_count;
} StepState;

void step_init_state(StepState *st)
{
    st->x = 0;
    st->y = 0;
    st->__rcc_loop_count = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->x);
    st->x = 1;
    rcc_push_value(hist, st->y);
    st->y = 2;
    if ((st->x < st->y)) {
        st->y += 3;
        rcc_push_branch(hist, 1);
    } else {
        st->y -= 1;
        rcc_push_branch(hist, 0);
    }
    st->__rcc_loop_count = 0;
    while ((st->x < 3)) {
        st->y += st->x;
        st->x += 1;
        st->__rcc_loop_count += 1;
    }
    rcc_push_loop(hist, st->__rcc_loop_count);
    st->__rcc_loop_count = 0;
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    st->__rcc_loop_count = rcc_pop_loop(hist);
    while (st->__rcc_loop_count > 0) {
        st->x -= 1;
        st->y -= st->x;
        st->__rcc_loop_count -= 1;
    }
    if (rcc_pop_branch(hist)) {
        st->y -= 3;
    } else {
        st->y += 1;
    }
    st->y = rcc_pop_value(hist);
    st->x = rcc_pop_value(hist);
}
