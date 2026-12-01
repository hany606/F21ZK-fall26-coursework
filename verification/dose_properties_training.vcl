-- Property P2 as used for property-driven training (report Sect. 4.2).
-- Same semantics as dose_properties.vcl; the notebook compiles this file into a
-- differentiable TensorFlow loss with vehicle_lang. It is kept separate so the
-- training loss can be adjusted without touching the verified specification.
-- The network outputs the dose in mg, so no un-scaling is done here
-- (yMean / yScale are kept only for reference).

type PatientState = Tensor Real [5]
type ModelInput = Tensor Real [5]
type ModelOutput = Tensor Real [1]

concentration = 0
temperature = 1
wbc = 2
age = 3
weight = 4

@network
regressor : ModelInput -> ModelOutput

xMean : PatientState
xMean = [1.338596047849161, 38.14699651095884, 13.95283316010279,
  54.42916666666667, 75.49362268447877]
xScale : PatientState
xScale = [1.176261906898475, 0.4904720988457297, 1.811247125958011,
  21.111094618049012, 15.05324141282136]
yMean = 128.4296426589864
yScale = 107.9280864354317

minimumPatientState : PatientState
minimumPatientState = [0.0, 30, 7,
  15.0, 45]

maximumPatientState : PatientState
maximumPatientState = [9, 45,
  25, 100, 120]

validPatientState : PatientState -> Bool
validPatientState x = forall i .
  minimumPatientState ! i <= x ! i <= maximumPatientState ! i

normalisePatientState : PatientState -> ModelInput
normalisePatientState x = foreach i .
  (x ! i - xMean ! i) / xScale ! i

doseMg : PatientState -> Real
doseMg x = regressor (normalisePatientState x) ! 0

recoveredRegion : PatientState -> Bool
recoveredRegion x =
  x ! concentration <= 0.5 and
  x ! temperature <= 37.5 and
  x ! wbc <= 12.0

@property
property2RecoveredLowDose : Bool
property2RecoveredLowDose = forall x .
  validPatientState x and recoveredRegion x =>
    0.0 <= doseMg x <= 20.0
