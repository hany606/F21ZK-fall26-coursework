-- Network-level properties of the dosing controller (report Sect. 4, Appendix A).
--
-- The ONNX network takes the standardised patient state and returns the dose
-- in mg (un-scaling and, for the Base+ReLU / PDT networks, the output ReLU are
-- part of the exported graph). The standardisation is done here, so every
-- property is stated in clinical units.
--
-- Usage (from the repository root):
--   vehicle verify --specification verification/dose_properties.vcl \
--     --network regressor:verification/models/base_300_v2.onnx \
--     --property property1DoseBounds --solver Marabou

type PatientState = Tensor Real [5]   -- [C, T, WBC, Age, Weight]
type ModelInput = Tensor Real [5]
type ModelOutput = Tensor Real [1]

concentration = 0
temperature = 1
wbc = 2
age = 3
weight = 4

@network
regressor : ModelInput -> ModelOutput

-- Standardisation statistics of the training split (verification/scalers_300.json).
xMean : PatientState
xMean = [1.338596047849161, 38.14699651095884, 13.95283316010279,
  54.42916666666667, 75.49362268447877]

xScale : PatientState
xScale = [1.176261906898475, 0.4904720988457297, 1.811247125958011,
  21.111094618049012, 15.05324141282136]

-- Valid input domain D. Deliberately wider than the range seen in the data.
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

-- Marabou only supports non-strict inequalities, so Vehicle turns the
-- negation "dose < 0" into "dose <= 0". For a network whose last layer is a
-- ReLU, dose = 0 then becomes a spurious counterexample. A tolerance of
-- 0.001 mg makes every counterexample a genuine violation.
tol : Real
tol = 0.001

-- P1: every valid patient state receives a non-negative dose.
@property
property1DoseBounds : Bool
property1DoseBounds = forall x .
  validPatientState x =>
    doseMg x + tol >= 0.0

-- P2: a recovered patient receives at most 20 mg (a loose bound; the data
-- never exceeds ~10 mg there). The lower bound dose >= 0 is P1.
@property
property2RecoveredLowDose : Bool
property2RecoveredLowDose = forall x .
  validPatientState x and recoveredRegion x =>
    doseMg x <= 20.0 + tol
