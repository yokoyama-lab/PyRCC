#include "rcc_runtime.h"



typedef struct StepState {
    int x;
    int x__1;
} StepState;

void step_init_state(StepState *st)
{
    st->x = 0;
    st->x__1 = 0;
}

void step_forward(StepState *st, RCCHistory *hist)
{
    rcc_push_value(hist, st->x);
    st->x = 1;
    {
        rcc_push_value(hist, st->x__1);
        st->x__1 = 2;
        st->x__1 += 1;
    }
    st->x += 4;
}

void step_reverse(StepState *st, RCCHistory *hist)
{
    st->x -= 4;
    {
        st->x__1 -= 1;
        st->x__1 = rcc_pop_value(hist);
    }
    st->x = rcc_pop_value(hist);
}
