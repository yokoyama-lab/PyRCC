#include "rcc_runtime.h"



typedef struct StepState {
    int x;
} StepState;

void step_init_state(StepState *st)
{
    st->x = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->x);
    st->x = 1;
    st->x += 2;
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    st->x -= 2;
    st->x = rcc_pop_value(hist);
}
