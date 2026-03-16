void step(void) {
    int x;
    x = 1;
    {
        int x;
        x = 2;
        x++;
    }
    x += 4;
}
