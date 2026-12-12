#pragma once

#include "ofMain.h"
#include <vector>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>

class ofxSplat {
public:
	// pointCloud : PLY file name in bin/data
	// maxSplats  : maximum number of splats to load (0 = no limit)
	// minOpacity : splats with opacity (after sigmoid) below this are skipped
	void setup(string pointCloud, size_t maxSplats = 0, float minOpacity = 0.0f);
	void update();
	void draw();

	~ofxSplat();

	// True after a PLY file has been loaded successfully
	bool isLoaded() const { return !positions.empty(); }
	size_t getNumSplats() const { return positions.size(); }

	// Built-in orbit camera (fitted to the data on load)
	ofEasyCam cam;

	// Camera used for rendering. Pass nullptr to go back to the built-in orbit camera.
	void setCamera(ofCamera* camera) { activeCam = camera ? camera : &cam; }
	ofCamera& getCamera() { return *activeCam; }

	// Re-place the orbit camera so the whole scene is visible
	void fitCamera();

	// Radius of the loaded scene in world units (90th percentile, after scaling)
	float getFitRadius() const { return fitRadius; }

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

	// Hide splats larger than this, as a fraction of the scene radius (0 = off).
	// Useful for removing big floaters (e.g. lens flare blobs).
	float maxSplatSize = 0.0f;

	// Data trained with anti-aliasing (auto-detected from the PLY header)
	bool antiAliased = false;

	// Debug: reproduce the original color bug
	bool legacyShOrder = false;

	// Reverse the depth sort order (shows the back side; used as an effect)
	bool reverseSort = false;

	// Debug: sort on the main thread every frame the view changes (slower, but never lags behind)
	bool syncSort = false;

private:
	ofCamera* activeCam = &cam;
	float fitRadius = 1.0f;

	ofShader shader;

	// Unit quad (4 corners) drawn once per splat with instancing
	ofVbo quadVbo;

	// Per-splat data on the GPU, read via buffer textures
	ofBufferObject geomBuffer;   // 4 RGBA32F texels per splat (position, opacity, color, covariance)
	ofTexture geomTex;
	ofBufferObject shBuffer;     // 6 RGBA32UI texels per splat (SH as half floats)
	ofTexture shTex;

	// Per-instance splat index in sorted order (updated every frame)
	ofBufferObject sortBuffer;
	std::vector<float> sortedIdx;

	// Splat centers (model space, unscaled) kept on the CPU for depth sorting
	std::vector<glm::vec3> positions;

	// ---- Background depth sort ----
	// The sort runs on a worker thread and only when the camera (or sort
	// direction) changes. draw() uploads the newest finished result.
	void startSortThread();
	void stopSortThread();
	void sortThreadFunc();
	// Scratch buffers for one sort (separate sets for the worker and the main thread)
	struct SortScratch {
		std::vector<float> depthKeys;
		std::vector<int32_t> depths;
		std::vector<uint32_t> counts;
		std::vector<uint32_t> starts;
	};
	void computeSort(const glm::mat4& projview, bool reverse, std::vector<float>& out, SortScratch& scratch);

	std::thread sortThread;
	std::mutex sortMutex;
	std::condition_variable sortCv;
	bool sortRequested = false;     // guarded by sortMutex
	bool sortExit = false;          // guarded by sortMutex
	bool sortResultReady = false;   // guarded by sortMutex
	glm::mat4 reqProjView;          // guarded by sortMutex
	bool reqReverse = false;        // guarded by sortMutex
	std::vector<float> sortResult;  // guarded by sortMutex

	// Last request sent from draw() (main thread only)
	glm::mat4 lastProjView;
	bool lastReverse = false;
	bool hasLastRequest = false;

	// Work buffers used only by the sort thread
	std::vector<float> sortWork;
	SortScratch workerScratch;

	// Used only by the main thread when syncSort is on
	SortScratch mainScratch;
};
