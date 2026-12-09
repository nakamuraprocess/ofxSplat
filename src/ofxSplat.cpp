#include "ofxSplat.h"
#include "ply.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <fstream>

namespace {
	// Path to the addon's shader folder, relative to bin/data.
	// Assumes the project lives 3 levels below the OF root (e.g. apps/myApps/myApp).
	const std::string kShaderPath = "../../../../../addons/ofxSplat/shaders/";

	// Per-splat layout in the buffer texture: 16 RGBA32F texels = 64 floats
	constexpr int kTexelsPerSplat = 16;
	constexpr int kFloatsPerSplat = kTexelsPerSplat * 4;

	// Must match 'scaler' in vert.glsl
	constexpr float kPositionScale = 300.0f;

	// Splat indices are passed to the shader as float; exact up to 2^24
	constexpr size_t kMaxExactFloatIndex = 16777216;
}

//--------------------------------------------------------------
// pointCloud : PLY file name in bin/data
// maxSplats  : maximum number of splats to load (0 = no limit)
// minOpacity : splats with opacity (after sigmoid) below this are skipped
//--------------------------------------------------------------
void ofxSplat::setup(string pointCloud, size_t maxSplats, float minOpacity){
	// Stop a running sort thread before replacing the data (setup may be called again)
	stopSortThread();
	hasLastRequest = false;

	if (!shader.load(kShaderPath + "vert.glsl", kShaderPath + "frag.glsl")) {
		std::cerr << "ofxSplat: failed to load shaders from " << ofToDataPath(kShaderPath, true) << endl;
	}

	const std::string filename = ofToDataPath(pointCloud);
	ply::PlyFile ply(filename);

	// Detect anti-aliased training from the header comment (e.g. Postshot)
	{
		std::ifstream f(filename, std::ios::binary);
		std::string head(8192, '\0');
		f.read(&head[0], head.size());
		head.resize((size_t)f.gcount());
		const size_t end = head.find("end_header");
		if (end != std::string::npos) head.resize(end);
		antiAliased = head.find("anti_aliasing=1") != std::string::npos;
		cout << "ofxSplat: anti-aliased = " << (antiAliased ? "yes" : "no") << endl;
	}

	// Create accessors
	const auto x = ply.accessor<float>("x");
	const auto y = ply.accessor<float>("y");
	const auto z = ply.accessor<float>("z");
	const auto opacity = ply.accessor<float>("opacity");
	const auto scale_0 = ply.accessor<float>("scale_0");
	const auto scale_1 = ply.accessor<float>("scale_1");
	const auto scale_2 = ply.accessor<float>("scale_2");
	const auto rot_qw = ply.accessor<float>("rot_0");
	const auto rot_qx = ply.accessor<float>("rot_1");
	const auto rot_qy = ply.accessor<float>("rot_2");
	const auto rot_qz = ply.accessor<float>("rot_3");
	// Spherical harmonics accessors
	const auto f_dc_0 = ply.accessor<float>("f_dc_0");
	const auto f_dc_1 = ply.accessor<float>("f_dc_1");
	const auto f_dc_2 = ply.accessor<float>("f_dc_2");

	// Create the f_rest accessors once and reuse them (much faster than per row)
	std::vector<ply::PlyAccessor<float>> sh;
	sh.reserve(45);
	for (size_t i = 0; i < 45; ++i){
		sh.push_back(ply.accessor<float>("f_rest_" + std::to_string(i)));
	}

	// ---- Select rows to load ----
	const size_t numRows = ply.num_vertices();

	// Pass 1: opacity filter
	std::vector<size_t> rows;
	rows.reserve(numRows);
	for (size_t row = 0; row < numRows; ++row) {
		const float op = 1.f / (1.f + std::exp(-opacity(row)));
		if (op >= minOpacity) rows.push_back(row);
	}

	// Pass 2: thin out evenly if still above the limit
	if (maxSplats > 0 && rows.size() > maxSplats) {
		std::vector<size_t> thinned;
		thinned.reserve(maxSplats);
		const double step = (double)rows.size() / (double)maxSplats;
		for (size_t i = 0; i < maxSplats; ++i) {
			thinned.push_back(rows[(size_t)(i * step)]);
		}
		rows.swap(thinned);
	}
	if (rows.size() > kMaxExactFloatIndex) {
		std::cerr << "ofxSplat: too many splats (" << rows.size() << "), limiting to " << kMaxExactFloatIndex << endl;
		rows.resize(kMaxExactFloatIndex);
	}
	cout << "ofxSplat: loading " << rows.size() << " / " << numRows << " splats" << endl;

	// ---- Read splat data ----
	std::vector<VertexData> vertices;   // temporary, released at the end of setup()
	vertices.reserve(rows.size());

	for (size_t row : rows) {
		VertexData temp;
		for (size_t i = 0; i < 45; ++i){
			temp.f_rest[i] = sh[i](row);
		}
		temp.x = x(row);
		temp.y = y(row);
		temp.z = z(row);

		temp.opacity = 1.f / (1.f + std::exp(-opacity(row)));
		temp.scale[0] = std::exp(scale_0(row));
		temp.scale[1] = std::exp(scale_1(row));
		temp.scale[2] = std::exp(scale_2(row));

		// Normalize the quaternion (w, x, y, z) without 8-bit quantization
		const float qw = rot_qw(row), qx = rot_qx(row), qy = rot_qy(row), qz = rot_qz(row);
		const float qlen = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
		temp.rot[0] = qw / qlen;
		temp.rot[1] = qx / qlen;
		temp.rot[2] = qy / qlen;
		temp.rot[3] = qz / qlen;

		temp.f_dc[0] = f_dc_0(row);
		temp.f_dc[1] = f_dc_1(row);
		temp.f_dc[2] = f_dc_2(row);

		vertices.push_back(temp);
	}

	positions.clear();
	if (vertices.empty()) {
		std::cerr << "ofxSplat: no splats loaded from " << filename << endl;
		return;
	}

	// ---- Subtract the center ----
	glm::vec3 center(0.0f);
	for (const auto& v : vertices) {
		center += glm::vec3(v.x, v.y, v.z);
	}
	center /= (float)vertices.size();
	for (auto& v : vertices) {
		v.x -= center.x;
		v.y -= center.y;
		v.z -= center.z;
	}

	// ---- Build the per-splat data buffer (one entry per splat, not per vertex) ----
	const size_t numSplats = vertices.size();
	std::vector<float> data(numSplats * kFloatsPerSplat, 0.0f);
	positions.resize(numSplats);

	for (size_t i = 0; i < numSplats; ++i) {
		const auto& v = vertices[i];
		positions[i] = glm::vec3(v.x, v.y, v.z);

		// Rotation matrix from quaternion (w, x, y, z)
		const double rot[4]   = { v.rot[0], v.rot[1], v.rot[2], v.rot[3] };
		const double scale[3] = { v.scale[0], v.scale[1], v.scale[2] };
		double M[9];
		M[0] = 1.0 - 2.0 * (rot[2] * rot[2] + rot[3] * rot[3]);
		M[1] = 2.0 * (rot[1] * rot[2] + rot[0] * rot[3]);
		M[2] = 2.0 * (rot[1] * rot[3] - rot[0] * rot[2]);
		M[3] = 2.0 * (rot[1] * rot[2] - rot[0] * rot[3]);
		M[4] = 1.0 - 2.0 * (rot[1] * rot[1] + rot[3] * rot[3]);
		M[5] = 2.0 * (rot[2] * rot[3] + rot[0] * rot[1]);
		M[6] = 2.0 * (rot[1] * rot[3] + rot[0] * rot[2]);
		M[7] = 2.0 * (rot[2] * rot[3] - rot[0] * rot[1]);
		M[8] = 1.0 - 2.0 * (rot[1] * rot[1] + rot[2] * rot[2]);

		// Apply scaling
		for (int j = 0; j < 9; ++j) {
			M[j] *= scale[j / 3];
		}

		// 3D covariance (upper triangle)
		float sigma[6];
		sigma[0] = M[0] * M[0] + M[3] * M[3] + M[6] * M[6];
		sigma[1] = M[0] * M[1] + M[3] * M[4] + M[6] * M[7];
		sigma[2] = M[0] * M[2] + M[3] * M[5] + M[6] * M[8];
		sigma[3] = M[1] * M[1] + M[4] * M[4] + M[7] * M[7];
		sigma[4] = M[1] * M[2] + M[4] * M[5] + M[7] * M[8];
		sigma[5] = M[2] * M[2] + M[5] * M[5] + M[8] * M[8];

		// Layout (64 floats = 16 texels), see vert.glsl:
		//  T0      : x, y, z, opacity
		//  T1      : f_dc r, g, b, sigma0
		//  T2      : sigma1, sigma2, sigma3, sigma4
		//  T3      : sigma5, 0, 0, 0
		//  T4..T15 : 45 SH coefficients (RGB-interleaved) + 3 padding
		float* d = &data[i * kFloatsPerSplat];
		d[0]  = v.x;
		d[1]  = v.y;
		d[2]  = v.z;
		d[3]  = v.opacity;
		d[4]  = v.f_dc[0];
		d[5]  = v.f_dc[1];
		d[6]  = v.f_dc[2];
		d[7]  = sigma[0];
		d[8]  = sigma[1];
		d[9]  = sigma[2];
		d[10] = sigma[3];
		d[11] = sigma[4];
		d[12] = sigma[5];

		// Reorder f_rest from channel-major (RRR..GGG..BBB) to
		// interleaved (RGB, RGB, ...) as expected by the vertex shader
		float* shOut = d + 16;
		for (int k = 0; k < 15; ++k) {
			shOut[k * 3 + 0] = v.f_rest[k];        // R
			shOut[k * 3 + 1] = v.f_rest[k + 15];   // G
			shOut[k * 3 + 2] = v.f_rest[k + 30];   // B
		}
	}

	// CPU copy of the full splat data is no longer needed
	vertices.clear();
	vertices.shrink_to_fit();

	// ---- Upload to the GPU ----
	GLint maxTexels = 0;
	glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &maxTexels);
	const size_t neededTexels = numSplats * kTexelsPerSplat;
	if ((size_t)maxTexels < neededTexels) {
		std::cerr << "ofxSplat: buffer texture too large (" << neededTexels
			 << " texels, max " << maxTexels << ")" << endl;
	}

	splatBuffer.allocate(data, GL_STATIC_DRAW);
	splatTex.allocateAsBufferTexture(splatBuffer, GL_RGBA32F);
	cout << "ofxSplat: GPU splat buffer " << data.size() * sizeof(float) / (1024.0 * 1024.0) << " MB" << endl;

	data.clear();
	data.shrink_to_fit();

	// Unit quad as a triangle strip, shared by all instances
	const glm::vec3 corners[4] = {
		glm::vec3(-2, -2, 0),
		glm::vec3( 2, -2, 0),
		glm::vec3(-2,  2, 0),
		glm::vec3( 2,  2, 0)
	};
	quadVbo.clear();
	quadVbo.setVertexData(corners, 4, GL_STATIC_DRAW);

	// Per-instance splat index (initially 0..N-1, re-sorted every frame)
	sortedIdx.resize(numSplats);
	for (size_t i = 0; i < numSplats; ++i) sortedIdx[i] = (float)i;
	sortBuffer.allocate(sortedIdx, GL_DYNAMIC_DRAW);

	shader.begin();
	const int idxLoc = shader.getAttributeLocation("splatIndex");
	if (idxLoc < 0) {
		std::cerr << "ofxSplat: attribute not found: splatIndex" << endl;
	} else {
		quadVbo.setAttributeBuffer(idxLoc, sortBuffer, 1, sizeof(float), 0);
		quadVbo.setAttributeDivisor(idxLoc, 1);   // advance once per instance
	}
	shader.end();

	startSortThread();

	// ---- Fit the camera to the data ----
	// Use the 90th percentile radius so stray outlier splats don't push the camera away
	std::vector<float> radii;
	radii.reserve(numSplats);
	for (const auto& p : positions) {
		const float rr = glm::length(p);
		if (std::isfinite(rr)) radii.push_back(rr);   // skip NaN / Inf
	}
	float radius = 1.0f;
	if (!radii.empty()) {
		const size_t k = std::min(radii.size() - 1, (size_t)(radii.size() * 0.9));
		std::nth_element(radii.begin(), radii.begin() + k, radii.end());
		radius = std::max(radii[k] * kPositionScale, 0.001f);
	}
	cout << "ofxSplat: fit radius: " << radius << endl;

	cam.setTarget(glm::vec3(0.0f));
	cam.setDistance(radius * fitDistance);
	cam.setNearClip(radius * 0.001f);
	cam.setFarClip(radius * 100.0f);
}

//--------------------------------------------------------------
void ofxSplat::update(){
}

//--------------------------------------------------------------
void ofxSplat::draw(){
	if (positions.empty()) return;

	cam.begin();

	ofDisableDepthTest();
	glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
	glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

	// Front-to-back blending (same as the WebGL version)
	glEnable(GL_BLEND);
	glBlendFuncSeparate(
		GL_ONE_MINUS_DST_ALPHA,
		GL_ONE,
		GL_ONE_MINUS_DST_ALPHA,
		GL_ONE);
	glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);

	shader.begin();

	// Model matrix: rotate 180 deg around X to convert from COLMAP (Y-down) to OF (Y-up)
	const glm::mat4 model = flipY
		? glm::rotate(glm::mat4(1.0f), glm::pi<float>(), glm::vec3(1, 0, 0))
		: glm::mat4(1.0f);
	const glm::mat4 view = cam.getModelViewMatrix() * model;

	shader.setUniformMatrix4f("view", view);
	shader.setUniformMatrix4f("projection", cam.getProjectionMatrix());

	// Per-splat data buffer texture
	shader.setUniformTexture("splatData", splatTex, 0);

	// Focal length in pixels. getFov() is the VERTICAL field of view,
	// and pixels are square, so fx == fy (both derived from the height).
	const float fov = cam.getFov();
	const float viewportWidth  = ofGetViewportWidth();
	const float viewportHeight = ofGetViewportHeight();
	const float focal = viewportHeight / (2.0f * tan(ofDegToRad(fov) / 2.0f));
	shader.setUniform2f("focal", focal, focal);
	shader.setUniform2f("viewport", viewportWidth, viewportHeight);

	// Camera position in model space (used for view-dependent SH color)
	const glm::vec3 camLocal = glm::vec3(glm::inverse(model) * glm::vec4(cam.getPosition(), 1.0f));
	shader.setUniform3f("cam_pos", camLocal);

	// Color grading
	shader.setUniform3f("tint", tint.r, tint.g, tint.b);
	shader.setUniform1f("brightness",  brightness);
	shader.setUniform1f("contrast",    contrast);
	shader.setUniform1f("saturation",  saturation);
	shader.setUniform1f("temperature", temperature);
	shader.setUniform1f("alphaScale",  alphaScale);
	shader.setUniform1i("antiAliased", antiAliased ? 1 : 0);

	// Splat scale
	shader.setUniform1f("splatScale", splatScale);

	// Debug switches
	shader.setUniform1i("legacyShOrder", legacyShOrder ? 1 : 0);

	// ---- Depth sort (background thread, only when the view changes) ----
	const glm::mat4 projview = cam.getProjectionMatrix() * view;
	const size_t numSplats = positions.size();

	bool gotNewOrder = false;
	{
		std::lock_guard<std::mutex> lock(sortMutex);

		// Request a new sort only if the camera or the sort direction changed
		if (!hasLastRequest || projview != lastProjView || reverseSort != lastReverse) {
			reqProjView = projview;
			reqReverse = reverseSort;
			sortRequested = true;
			sortCv.notify_one();

			lastProjView = projview;
			lastReverse = reverseSort;
			hasLastRequest = true;
		}

		// Take the newest finished result, if any
		if (sortResultReady) {
			sortedIdx.swap(sortResult);
			sortResultReady = false;
			gotNewOrder = true;
		}
	}

	// Upload outside the lock so the sort thread is not blocked
	if (gotNewOrder) {
		sortBuffer.updateData(0, sortedIdx);
	}

	// Draw one quad per splat in the current sorted order
	quadVbo.drawInstanced(GL_TRIANGLE_STRIP, 0, 4, (int)numSplats);

	shader.end();

	cam.end();

	// Composite the background behind the splats.
	// With front-to-back blending, dst alpha holds the accumulated coverage,
	// so the background is added only where splats are not opaque.
	ofPushStyle();
	ofSetColor(bgColor);
	glBlendFuncSeparate(GL_ONE_MINUS_DST_ALPHA, GL_ONE,
						GL_ONE_MINUS_DST_ALPHA, GL_ONE);
	ofDrawRectangle(0, 0, ofGetWidth(), ofGetHeight());
	ofPopStyle();
	ofEnableAlphaBlending();   // restore OF's default blend mode
}

//--------------------------------------------------------------
ofxSplat::~ofxSplat(){
	stopSortThread();
}

//--------------------------------------------------------------
void ofxSplat::startSortThread(){
	stopSortThread();
	{
		std::lock_guard<std::mutex> lock(sortMutex);
		sortExit = false;
		sortRequested = false;
		sortResultReady = false;
		sortResult.assign(positions.size(), 0.0f);
	}
	sortThread = std::thread(&ofxSplat::sortThreadFunc, this);
}

//--------------------------------------------------------------
void ofxSplat::stopSortThread(){
	if (!sortThread.joinable()) return;
	{
		std::lock_guard<std::mutex> lock(sortMutex);
		sortExit = true;
	}
	sortCv.notify_one();
	sortThread.join();
}

//--------------------------------------------------------------
void ofxSplat::sortThreadFunc(){
	while (true) {
		glm::mat4 projview;
		bool reverse;
		{
			std::unique_lock<std::mutex> lock(sortMutex);
			sortCv.wait(lock, [this] { return sortRequested || sortExit; });
			if (sortExit) break;
			projview = reqProjView;
			reverse = reqReverse;
			sortRequested = false;
		}

		// Heavy work without holding the lock
		computeSort(projview, reverse, sortWork);

		{
			std::lock_guard<std::mutex> lock(sortMutex);
			sortResult.swap(sortWork);
			sortResultReady = true;
		}
	}
}

//--------------------------------------------------------------
// 16-bit counting sort of splats by depth (front to back, or back to front if reverse).
// Writes the splat index for each draw position into 'out'.
//--------------------------------------------------------------
void ofxSplat::computeSort(const glm::mat4& projview, bool reverse, std::vector<float>& out){
	const size_t numSplats = positions.size();
	const float s = kPositionScale;

	depthKeys.resize(numSplats);
	depths.resize(numSplats);
	out.resize(numSplats);

	// Float depth in the same (scaled) space as the shader
	float minDepth =  std::numeric_limits<float>::max();
	float maxDepth = -std::numeric_limits<float>::max();
	for (size_t i = 0; i < numSplats; i++) {
		const glm::vec3& p = positions[i];
		const float d = projview[0][2] * p.x * s +
		                projview[1][2] * p.y * s +
		                projview[2][2] * p.z * s +
		                projview[3][2];
		depthKeys[i] = d;
		if (std::isfinite(d)) {
			minDepth = std::min(minDepth, d);
			maxDepth = std::max(maxDepth, d);
		}
	}

	// Quantize the full [min, max] range into 65536 buckets
	const double depthRange = (double)maxDepth - (double)minDepth;
	const double depthInv = (depthRange > 0) ? ((256.0 * 256.0 - 1) / depthRange) : 0.0;

	counts.assign(256 * 256, 0);
	for (size_t i = 0; i < numSplats; i++) {
		const float d = std::isfinite(depthKeys[i]) ? depthKeys[i] : maxDepth;
		int32_t nd = (int32_t)((d - minDepth) * depthInv);
		nd = std::max(0, std::min(nd, 256 * 256 - 1));
		depths[i] = nd;
		counts[nd]++;
	}

	starts.resize(256 * 256);
	uint32_t total = 0;
	for (int i = 0; i < 256 * 256; i++) {
		starts[i] = total;
		total += counts[i];
	}

	for (size_t i = 0; i < numSplats; i++) {
		uint32_t pos = starts[depths[i]]++;
		if (reverse) pos = (uint32_t)(numSplats - 1 - pos);   // far-to-near
		out[pos] = (float)i;
	}
}
