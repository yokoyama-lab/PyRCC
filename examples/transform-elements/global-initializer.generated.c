#include "rcc_runtime.h"



typedef struct StepState {
    int g;
    int h;
    int x;
} StepState;

void step_init_state(StepState *st)
{
    st->g = 7;
    st->h = 1;
    st->x = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->x);
    st->x = (st->g + st->h);
    st->g += 1;
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    st->g -= 1;
    st->x = rcc_pop_value(hist);
}
