GestureDrone
Software Design Specification (SDS)
Version: 1.0
Date: December 13, 2026
Project type: Computer vision, gesture recognition, and 3D simulation

1. Project Overview
1.1 Objective
Develop a computer-vision-based gesture recognition system that identifies six predefined hand gestures using a laptop webcam and translates them into virtual interface commands in a 3D quadcopter simulation.
The system will process images locally on the computer.
1.2 Project Goals
Detect and track a human hand in real time.
Extract and process 21 hand landmarks.
Recognize six predefined gestures.
Implement both mathematical and machine-learning recognition methods.
Compare the performance of both recognition approaches.
Develop a 3D virtual quadcopter environment.
Connect gesture recognition to the virtual environment.
Measure accuracy, reliability, and processing performance.
1.3 Project Constraints
Development computer: ASUS ROG Zephyrus M15.
Operating system: Windows.
Image processing: Local computer.
Camera: Laptop webcam.
Programming language: Python.
No 3D printer required for software development.
Initial demonstration target: One week.
Initial validation: Software and simulation only.

2. Functional Requirements
ID
Requirement
Priority
FR-01
Access webcam video
High
FR-02
Detect a hand
High
FR-03
Extract 21 hand landmarks
High
FR-04
Recognize six gestures
High
FR-05
Calculate landmark geometry
High
FR-06
Train an ML classifier
Medium
FR-07
Compare both classifiers
High
FR-08
Process recognized gestures into interface commands
High
FR-09
Display recognition results
High
FR-10
Display a 3D virtual quadcopter
High
FR-11
Update virtual interface states
High
FR-12
Handle uncertain or missing detections
High
FR-13
Record performance measurements
Medium


3. Gesture Definitions
Gesture
Recognition Label
Virtual Action
Open palm
OPEN_PALM
Pause simulation
Closed fist
CLOSED_FIST
Enter safe/locked state
Thumbs up
THUMBS_UP
Confirm selection
V sign
VICTORY
Change camera view
Index pointing
POINTING
Select interface element
Pinch
PINCH
Adjust virtual interface control

These gestures control the demonstration interface, not a physical aircraft.

4. Software Technology Stack
Technology
Purpose
Python
Main programming language
OpenCV
Webcam and image processing
MediaPipe
Hand landmark detection
NumPy
Mathematical calculations
scikit-learn
Machine-learning classification
Panda3D
3D visualization and simulation
Git
Version control
GitHub
Source-code management
VS Code
Development environment


5. System Architecture
The application will contain the following components:
5.1 Camera Module
Initialize webcam.
Capture video frames.
Handle camera errors.
Provide frames to the vision module.
5.2 Computer Vision Module
Process incoming images.
Detect hand landmarks.
Extract normalized coordinates.
Visualize detected landmarks.
5.3 Gesture Recognition Module
Two independent recognition approaches will be implemented.
A. Geometric classifier
Analyze finger positions.
Calculate distances and angles.
Apply mathematical classification rules.
B. Machine-learning classifier
Collect labeled landmark data.
Prepare training and testing datasets.
Train a classification model.
Evaluate predictions on unseen samples.
5.4 Command Processing Module
Receive gesture classifications.
Validate recognition confidence.
Apply temporal consistency checks.
Convert recognized gestures into virtual interface actions.
Manage application states.
5.5 Interface Module
Display webcam feed.
Display detected landmarks.
Show recognized gesture.
Display recognition confidence.
Show current application state.
5.6 3D Simulation Module
Render a virtual quadcopter.
Display a 3D environment.
Provide different camera views.
Reflect virtual interface states.
Support demonstration and testing.
5.7 Testing Module
Test individual components.
Measure classification accuracy.
Measure false classifications.
Measure processing latency.
Compare geometric and ML approaches.

6. Data Flow
Webcam captures an image.
OpenCV provides the image frame.
MediaPipe detects the hand.
The system extracts 21 landmarks.
The landmarks are passed to the recognition module.
Both classification approaches can process the same input.
The selected recognition result is passed to command processing.
The command processor validates the result.
The interface and 3D simulation update.
Testing tools record performance measurements.

7. Nonfunctional Requirements
Performance
Process video continuously.
Minimize recognition latency.
Maintain stable application performance.
Reliability
Handle missing hand detections.
Avoid treating uncertain predictions as confirmed gestures.
Require consistent recognition before changing interface states.
Modularity
Keep camera, vision, recognition, command processing, and simulation components separate.
Allow individual components to be tested independently.
Privacy
Process webcam footage locally.
Do not store raw video by default.
Store only the landmark data needed for experiments when required.
Maintainability
Use descriptive names.
Document important functions.
Keep dependencies organized.
Track code changes using Git.

8. Testing and Evaluation
The following measurements will be collected:
Metric
Purpose
Classification accuracy
Percentage of correct predictions
Precision
How often a predicted gesture is correct
Recall
How often actual gestures are detected
Confusion matrix
Shows which gestures are confused
Processing latency
Time taken to process an input
Frame rate
Number of processed frames per second

The geometric and ML classifiers will be evaluated using the same held-out test data.

9. Development Plan
Phase
Deliverable
1. Requirements and architecture
Software design specification
2. Environment setup
Working Python project
3. Camera and vision
Live hand tracking
4. Geometric recognition
Six gesture classifier
5. ML recognition
Trained classifier
6. Command processing
Validated virtual interface events
7. 3D simulation
Virtual quadcopter environment
8. Integration and testing
Complete software demonstration


10. Project Success Criteria
The initial project will be considered successful when:
The webcam operates reliably.
MediaPipe detects and tracks a hand.
All six gestures can be recognized.
Both classification approaches can be evaluated.
The system displays recognition results.
Gesture events update the 3D simulation interface.
The application handles missing or uncertain detections.
Performance measurements are documented.

11. Future Development
Potential future improvements include:
More sophisticated gesture recognition.
Improved tracking under different lighting conditions.
Two-hand gesture recognition.
A more detailed 3D environment.
More advanced ML models.
Additional testing and benchmarking.
Evaluation of documented interfaces and safety requirements for future hardware integration.

End of Software Design Specification — Version 1.0

