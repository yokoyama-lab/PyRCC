#include "rcc_runtime.h"



typedef struct StepState {
    int x;
    int y;
} StepState;

void step_init_state(StepState *st)
{
    st->x = 0;
    st->y = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->x);
    st->x = 1;
    if ((st->x < 2)) {
        rcc_push_value(hist, st->y);
        st->y = 4;
        rcc_push_branch(hist, 1);
    } else {
        rcc_push_value(hist, st->y);
        st->y = 0;
        rcc_push_branch(hist, 0);
    }
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    if (rcc_pop_branch(hist)) {
        st->y = rcc_pop_value(hist);
    } else {
        st->y = rcc_pop_value(hist);
    }
    st->x = rcc_pop_value(hist);
}
