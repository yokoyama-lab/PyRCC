void step(void) {
    int x;
    int y;
    x = 1;
    y = 2;
    if (x < y) {
        y = y + 3;
    } else {
        y = y - 1;
    }
    while (x < 3) {
        y = y + x;
        x = x + 1;
    }
}
