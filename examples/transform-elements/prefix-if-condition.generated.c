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
    rcc_push_value(hist, st->y);
    st->y = 2;
    st->x += 1;
    if (((st->x != 0) && (st->y != 0))) {
        st->y += st->x;
        rcc_push_branch(hist, 1);
    } else {
        rcc_push_branch(hist, 0);
    }
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    if (rcc_pop_branch(hist)) {
        st->y -= st->x;
    } else {
    }
    st->x -= 1;
    st->y = rcc_pop_value(hist);
}
