#pragma once

#include "ofMain.h"
#include "ofxSplat.h"
#include "ofxGui.h"

class ofApp : public ofBaseApp {
public:
    void setup() override;
    void update() override;
    void draw() override;
    void keyPressed(int key) override;

private:
    ofxSplat splat;

    // ---- GUI ----
    ofxPanel gui;
    bool showGui = true;

    ofParameterGroup colorGroup;
    ofParameter<ofColor> tint;
    ofParameter<float> brightness;
    ofParameter<float> contrast;
    ofParameter<float> saturation;
    ofParameter<float> temperature;
    ofParameter<float> alphaScale;

    ofParameterGroup viewGroup;
    ofParameter<ofColor> bgColor;
    ofParameter<bool> flipY;
    ofParameter<float> splatScale;

    ofParameterGroup debugGroup;
    ofParameter<bool> legacyShOrder;
    ofParameter<bool> legacyViewDir;


    ofxButton resetButton;
    void resetColor();
};
