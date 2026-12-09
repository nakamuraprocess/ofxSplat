#pragma once

#include "ofMain.h"
#include <vector>
#include <cstdint>

// Per-splat data read from the PLY file
struct VertexData {
    float x, y, z;
    float opacity;
    float scale[3];
    float rot[4];       // quaternion (w, x, y, z)
    float f_dc[3];      // SH degree 0 (base color)
    float f_rest[45];   // SH degree 1..3, channel-major (RRR..GGG..BBB)
};

class ofxSplat {
public:
    // pointCloud : PLY file name in bin/data
    // maxSplats  : maximum number of splats to load (0 = no limit)
    // minOpacity : splats with opacity (after sigmoid) below this are skipped
    void setup(string pointCloud, size_t maxSplats = 0, float minOpacity = 0.0f);
    void update();
    void draw();

    ofEasyCam cam;

    // Camera distance relative to the data radius (smaller = closer).
    // Set before setup().
    float fitDistance = 1.5f;

    // Background color (default: dark gray)
    ofFloatColor bgColor = ofColor(60, 60, 60);

    // Color grading parameters (sent to the shader every frame)
    ofFloatColor tint = ofFloatColor(1.0f, 1.0f, 1.0f);
    float brightness  = 0.0f;
    float contrast    = 1.0f;
    float saturation  = 1.0f;
    float temperature = 0.0f;
    float alphaScale  = 1.0f;
    // Data trained with anti-aliasing (auto-detected from the PLY header)
    bool antiAliased = false;

    // Flip upside down (COLMAP is Y-down, OF is Y-up)
    bool flipY = true;

    // Splat size multiplier (1 = original, >1 = softer / blurrier look)
    float splatScale = 1.0f;

    // Debug: reproduce the original color bugs
    bool legacyShOrder = false;

private:
    ofShader shader;
    ofVboMesh mesh;
    std::vector<VertexData> vertices;

    // Single GPU buffer holding all interleaved per-vertex splat data
    ofBufferObject splatBuffer;

    // Buffers reused every frame by the depth sort
    std::vector<int32_t> depths;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> starts;
    std::vector<ofIndexType> sortedIndices;

    std::vector<float> depthKeys; // per-splat float depth for sorting
};
