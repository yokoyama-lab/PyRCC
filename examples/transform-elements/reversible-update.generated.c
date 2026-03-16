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
    st->x += 3;
    st->x -= 1;
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    st->x += 1;
    st->x -= 3;
}
