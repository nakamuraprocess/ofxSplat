#pragma once

#include "ofMain.h"
#include "ofxSplat.h"
#include "ofxImGui.h"

class ofApp : public ofBaseApp {
public:
	void setup() override;
	void update() override;
	void draw() override;
	void keyPressed(int key) override;
	void dragEvent(ofDragInfo dragInfo) override;

private:
	ofxSplat splat;

	// ---- GUI ----
	ofxImGui::Gui gui;
	bool showGui = true;
	void drawGui();

	// ---- Loading ----
	// Loading is deferred by one frame so the "Loading..." message can be shown first
	std::string pendingPath;
	int pendingFrames = 0;
	std::string loadedName;
	std::string statusMessage;
	int maxSplats = 0;          // 0 = no limit
	float minOpacity = 0.0f;
	void requestLoad(const std::string& path);
	void openLoadDialog();

	// ---- Settings ----
	const std::string settingsFile = "settings.json";
	void saveSettings();
	void loadSettings();
	void resetColor();
};
