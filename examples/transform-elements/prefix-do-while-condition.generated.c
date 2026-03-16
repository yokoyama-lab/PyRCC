#include "rcc_runtime.h"



typedef struct StepState {
    int x;
    int __rcc_loop_count;
} StepState;

void step_init_state(StepState *st)
{
    st->x = 0;
    st->__rcc_loop_count = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    {
        st->x += 1;
    }
    st->x += 1;
    st->__rcc_loop_count = 0;
    while ((st->x < 5)) {
        st->x += 1;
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
        st->x -= 1;
        st->__rcc_loop_count -= 1;
    }
    st->x -= 1;
    {
        st->x -= 1;
    }
}
