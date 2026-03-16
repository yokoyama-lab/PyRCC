#include "rcc_runtime.h"



typedef struct StepState {
    int x;
    int y;
    int __rcc_loop_count;
    int __rcc_loop_count_1;
} StepState;

void step_init_state(StepState *st)
{
    st->x = 0;
    st->y = 0;
    st->__rcc_loop_count = 0;
    st->__rcc_loop_count_1 = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->x);
    st->x = 0;
    st->__rcc_loop_count = 0;
    while ((st->x < 2)) {
        rcc_push_value(hist, st->y);
        st->y = 0;
        st->__rcc_loop_count_1 = 0;
        while ((st->y < 2)) {
            st->y += 1;
            st->__rcc_loop_count_1 += 1;
        }
        rcc_push_loop(hist, st->__rcc_loop_count_1);
        st->__rcc_loop_count_1 = 0;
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
        st->__rcc_loop_count_1 = rcc_pop_loop(hist);
        while (st->__rcc_loop_count_1 > 0) {
            st->y -= 1;
            st->__rcc_loop_count_1 -= 1;
        }
        st->y = rcc_pop_value(hist);
        st->__rcc_loop_count -= 1;
    }
    st->x = rcc_pop_value(hist);
}
