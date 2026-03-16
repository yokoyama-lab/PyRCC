#include "rcc_runtime.h"



typedef struct StepState {
    int i;
    int x;
    int __rcc_loop_count;
} StepState;

void step_init_state(StepState *st)
{
    st->i = 0;
    st->x = 0;
    st->__rcc_loop_count = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->i);
    st->i = 0;
    st->x += 1;
    st->__rcc_loop_count = 0;
    while ((st->x < 4)) {
        st->x += st->i;
        st->i += 1;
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
        st->i -= 1;
        st->x -= st->i;
        st->__rcc_loop_count -= 1;
    }
    st->x -= 1;
    st->i = rcc_pop_value(hist);
}
