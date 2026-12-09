#pragma once

#include "ofMain.h"
#include <cstdint>
#include <vector>

// Per-splat data read from the PLY file
struct VertexData {
	float x, y, z;
	float opacity;
	float scale[3];
	float rot[4]; // quaternion (w, x, y, z)
	float f_dc[3]; // SH degree 0 (base color)
	float f_rest[45]; // SH degree 1..3, channel-major (RRR..GGG..BBB)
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

	bool flipY = true;
	// Camera distance relative to the data radius (smaller = closer)
	float fitDistance = 1.5f;

	// Background color (default: SuperSplat-like gray)
	ofFloatColor bgColor = ofFloatColor(0.235f, 0.235f, 0.235f);
	// Color grading parameters (sent to the shader every frame)
	ofFloatColor tint = ofFloatColor(1.0f, 1.0f, 1.0f);
	float brightness = 0.0f;
	float contrast = 1.0f;
	float saturation = 1.0f;
	float temperature = 0.0f;
	float alphaScale = 1.0f;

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
};
