#pragma once

#include "ofMain.h"
#include <vector>
#include <cstdint>

// Per-splat data read from the PLY file (temporary, used only during setup)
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

	// Flip upside down (COLMAP is Y-down, OF is Y-up)
	bool flipY = true;

	// Background color (default: dark gray)
	ofFloatColor bgColor = ofColor(60, 60, 60);

	// Color grading parameters (sent to the shader every frame)
	ofFloatColor tint = ofFloatColor(1.0f, 1.0f, 1.0f);
	float brightness  = 0.0f;
	float contrast    = 1.0f;
	float saturation  = 1.0f;
	float temperature = 0.0f;
	float alphaScale  = 1.0f;

	// Splat size multiplier (1 = original, >1 = softer / blurrier look)
	float splatScale = 1.0f;

	// Data trained with anti-aliasing (auto-detected from the PLY header)
	bool antiAliased = false;

	// Debug: reproduce the original color bug
	bool legacyShOrder = false;

	// Reverse the depth sort order (shows the back side; used as an effect)
	bool reverseSort = false;

private:
	ofShader shader;

	// Unit quad (4 corners) drawn once per splat with instancing
	ofVbo quadVbo;

	// Per-splat data on the GPU (16 RGBA32F texels per splat), read via a buffer texture
	ofBufferObject splatBuffer;
	ofTexture splatTex;

	// Per-instance splat index in sorted order (updated every frame)
	ofBufferObject sortBuffer;
	std::vector<float> sortedIdx;

	// Splat centers (model space, unscaled) kept on the CPU for depth sorting
	std::vector<glm::vec3> positions;

	// Buffers reused every frame by the depth sort
	std::vector<float> depthKeys;
	std::vector<int32_t> depths;
	std::vector<uint32_t> counts;
	std::vector<uint32_t> starts;
};
