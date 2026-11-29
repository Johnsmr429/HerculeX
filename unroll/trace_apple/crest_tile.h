#ifndef CREST_TILE_H
#define CREST_TILE_H

typedef struct {
    int tZ, tY, tX, hZ, hY, hX;
    int gZ, gY, gX;
    int pz0, py0, px0;
    int cz0, cz1, cy0, cy1, cx0, cx1;
    int stride, lz, ly, lx, nz, ny, nx;
    int y0, x0, r;
    float s_min, curv_min;
} CrestTile;

typedef struct {
    float x, y, z, nx, ny, nz, score, depth;
    unsigned int key;
} CrestPt;

#endif
