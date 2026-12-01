% run_nn_experiments - closed-loop reachability of the oral (Bateman) model
%    with a neural-network dosing controller. Same plant and parameters as
%    run_experiments.m, but instead of an arbitrary dose D in U, at every
%    dosing instant the network computes D = NN(C, T, WBC, Age, Weight).
%
%    State: x = [A; C; T; WBC; Age; Weight]   (Age, Weight constant)
%       dA/dt   = -Ka*A
%       dC/dt   =  Ka*A/Vd - Ke*C
%       dT/dt   = k_inf_T - b_temp*C - k_home_T*(T - T_set)
%       dWBC/dt = k_inf_W - c_wbc*C  - k_home_W*(WBC - WBC_set)
%       every ttd hours: A <- A + NN(C, T, WBC, Age, Weight)
%
%    Unsafe set (overdose): C >= C_safe
%
%    Networks (weights from networks/onnx_to_mat.py, input order
%    [C, T, WBC, Age, Weight], normalisation folded into the CORA network):
%       base300v2 - Base+ReLU network (verification/models/base_300_v2.onnx),
%                   the one analysed in the report (Sect. 5.3)
%       pdt300v2  - PDT network (verification/models/pdt_property2_v2.onnx)
%
%    Results: results_nn/<net>_<scenario>.png and results_nn/summary.csv
%
%    Usage: run_nn_experiments            % all networks x all scenarios
%           run_nn_experiments({'base300v2'}, {'naive_patient'})
%    Requires CORA on the path (see setup_cora.m). naive_population is split
%    into 3^4 boxes and takes ~15 min per network; the others take < 30 s.

function summary = run_nn_experiments(netIds, scenIds)

here = fileparts(mfilename('fullpath'));
outDir = fullfile(here, 'results_nn');
if ~isfolder(outDir), mkdir(outDir); end

setup_cora();

% scenarios: name, lower / upper bound of [C; T; WBC; Age; Weight], number
% of splits per dimension of T, WBC, Age, Weight (1 = no splitting)
scenarios = {
    'naive_patient',    [0;  39; 15.5; 49; 74],   [0;  39.5; 16.5; 51; 76],  1;
    'naive_population', [0;  38.5; 12; 18; 50],   [0;  40;   20;   89; 100], 3;
    'pre-dosed',        [10; 39; 15.5; 49; 74],   [20; 39.5; 16.5; 51; 76],  1;
    'near-threshold',   [28.5; 39; 15.5; 49; 74], [29.9; 39.5; 16.5; 51; 76], 1};
allNets = {'base300v2', 'pdt300v2'};   % Base+ReLU and PDT networks

if nargin < 1 || isempty(netIds), netIds = allNets; end
if nargin < 2 || isempty(scenIds), scenIds = scenarios(:, 1)'; end

rows = {};
for n = 1:numel(netIds)
    nn = load_controller(netIds{n}, here);
    for s = 1:numel(scenIds)
        e = find(strcmp(scenarios(:, 1), scenIds{s}));
        [r, fig] = reach_nn(nn, netIds{n}, scenarios{e, 1}, scenarios{e, 2}, scenarios{e, 3}, scenarios{e, 4});
        exportgraphics(fig, fullfile(outDir, [netIds{n} '_' scenarios{e, 1} '.png']), ...
            'BackgroundColor', 'white', 'Resolution', 150);
        close(fig);
        rows(end+1, :) = {netIds{n}, scenarios{e, 1}, r.maxC, r.maxCsim, ...
            r.Dmin, r.Dmax, r.DminSim, r.DmaxSim, r.Tend, r.WBCend, r.res, r.time}; %#ok<AGROW>
    end
end

summary = cell2table(rows, 'VariableNames', {'net', 'scenario', 'maxC_reach', ...
    'maxC_sim', 'Dmin_reach', 'Dmax_reach', 'Dmin_sim', 'Dmax_sim', ...
    'Tend_max', 'WBCend_max', 'result', 'time_s'});
disp(summary)
f = fullfile(outDir, 'summary.csv');
if nargin >= 1 && isfile(f)       % partial run: merge into existing summary
    old = readtable(f, 'TextType', 'char');
    keep = ~ismember(strcat(old.net, '|', old.scenario), strcat(summary.net, '|', summary.scenario));
    summary = [old(keep, :); summary];
end
writetable(summary, f);

end


% -------------------------------------------------------------------------
function nn = load_controller(id, here)
% load_controller - CORA network mapping physical [C;T;WBC;Age;Weight] to a
%    dose in mg: normalise (folded into layer 1) -> ONNX layers -> ReLU

sc = jsondecode(fileread(fullfile(here, '..', 'verification', 'scalers_300.json')));
mu = sc.x_mean; sd = sc.x_scale;   % the ONNX output is already the dose in mg

M = load(fullfile(here, 'networks', [id '.mat']));
W0 = diag(1 ./ sd); b0 = -mu ./ sd;
layers = {nnLinearLayer(M.W1 * W0, M.W1 * b0 + M.b1)};   % fold normalisation
if strcmp(strtrim(M.act1), 'relu'), layers{end+1} = nnReLULayer(); end
for i = 2:M.nLayers
    layers{end+1} = nnLinearLayer(M.(sprintf('W%d', i)), M.(sprintf('b%d', i))); %#ok<AGROW>
    if strcmp(strtrim(M.(sprintf('act%d', i))), 'relu')
        layers{end+1} = nnReLULayer(); %#ok<AGROW>
    end
end
layers{end+1} = nnReLULayer();   % dose >= 0 (already in the ONNX graph; kept as a safeguard)
nn = neuralNetwork(layers);

% check against onnxruntime reference doses (networks/check_networks.py)
ref = readtable(fullfile(here, 'networks', 'reference_outputs.csv'));
X = [ref.C ref.T ref.WBC ref.Age ref.Weight]';
d = nn.evaluate(X);
err = max(abs(d(:) - max(ref.(id), 0)));
fprintf('network %s: %d layers, max |CORA - onnxruntime| = %.2e mg\n', id, numel(layers), err);
assert(err < 1e-2, 'network %s does not match ONNX reference', id);
end


% -------------------------------------------------------------------------
function [tb, lob, hib] = envelope(Rall, dim)
% envelope - per-time-step interval hull of dimension dim over several reachSets
tb = []; lob = []; hib = [];
for b = 1:numel(Rall)
    tt = []; lo = []; hi = [];
    for i = 1:length(Rall{b})
        for j = 1:length(Rall{b}(i).timeInterval.set)
            I = interval(project(Rall{b}(i).timeInterval.set{j}, dim));
            ti = Rall{b}(i).timeInterval.time{j};
            tt = [tt; infimum(ti); supremum(ti)]; %#ok<AGROW>
            lo = [lo; infimum(I); infimum(I)]; hi = [hi; supremum(I); supremum(I)]; %#ok<AGROW>
        end
    end
    if isempty(tb), tb = tt; lob = lo; hib = hi;
    else, lob = min(lob, lo); hib = max(hib, hi); end
end
end


% -------------------------------------------------------------------------
function boxes = split_box(X0, nSplit)
% split_box - split X0 into nSplit pieces along T, WBC, Age, Weight (dims 3:6)
lo = infimum(X0); hi = supremum(X0);
dims = 3:6;
g = cell(1, numel(dims));
[g{:}] = ndgrid(1:nSplit);
boxes = cell(numel(g{1}), 1);
for b = 1:numel(g{1})
    l = lo; u = hi;
    for d = 1:numel(dims)
        w = (hi(dims(d)) - lo(dims(d))) / nSplit;
        l(dims(d)) = lo(dims(d)) + (g{d}(b) - 1) * w;
        u(dims(d)) = l(dims(d)) + w;
    end
    boxes{b} = interval(l, u);
end
end


% -------------------------------------------------------------------------
function [r, fig] = reach_nn(nn, netId, scen, lb, ub, nSplit)

disp("BENCHMARK: NN dosing " + netId + ", scenario " + scen)
rng(1)

% Parameters (as in run_experiments.m) ------------------------------------
p.Ka = 4.5; p.Ke = 3.5; p.Vd = 10; p.C_safe = 30; p.ttd = 2;
p.b_temp = 0.005; p.c_wbc = 0.02;
p.k_inf_T = 0.08; p.k_home_T = 0.12; p.k_inf_W = 0.12; p.k_home_W = 0.04;
p.T_set = 37.0; p.WBC_set = 8.0;

nDoses = 12;          % 24 h
nSim = 25;
tFinal = nDoses * p.ttd;
n = 6; iA = 1; iC = 2; iT = 3; iW = 4;
P = [zeros(5, 1), eye(5)];            % state -> NN input [C;T;WBC;Age;Weight]

% Reachability settings ---------------------------------------------------
options.timeStep = 0.01;
options.alg = 'lin';
options.tensorOrder = 2;
options.taylorTerms = 4;
options.zonotopeOrder = 50;
optNN.nn = struct('poly_method', 'singh');

f = @(x, u) [ -p.Ka*x(1);
              p.Ka*x(1)/p.Vd - p.Ke*x(2);
              p.k_inf_T - p.b_temp*x(2) - p.k_home_T*(x(3) - p.T_set);
              p.k_inf_W - p.c_wbc*x(2)  - p.k_home_W*(x(4) - p.WBC_set);
              0; 0];
sys = nonlinearSys('pkpd_oral_nn', f, n, 1);

X0 = interval([0; lb], [0; ub]);

% Reachability analysis ---------------------------------------------------
% at each dosing instant: D = NN(P*S) as a polyZonotope sharing factors with
% S, so A <- A + D keeps the dependency between state and dose. Wide initial
% boxes are split into nSplit pieces along T, WBC, Age and Weight; each piece
% is analysed separately and the worst case is taken (sound union).
t = tic;
boxes = split_box(X0, nSplit);
Rall = cell(numel(boxes), 1);
maxC = -Inf; Dlo = Inf(nDoses, 1); Dhi = -Inf(nDoses, 1); Send = [];
for b = 1:numel(boxes)
    R = [];
    S = zonotope(boxes{b});
    for k = 1:nDoses
        pS = polyZonotope(S);
        D = nn.evaluate(P * pS, optNN);
        IV = interval(D);
        Dlo(k) = min(Dlo(k), infimum(IV)); Dhi(k) = max(Dhi(k), supremum(IV));
        Rinit = [eye(n), [1; zeros(n-1, 1)]] * stack(pS, D);

        params.tStart = (k-1) * p.ttd;
        params.tFinal = k * p.ttd;
        params.R0 = zonotope(Rinit);
        params.U = zonotope(0);
        Rk = reach(sys, params, options);
        R = add(R, Rk);

        for i = 1:length(Rk)
            for j = 1:length(Rk(i).timeInterval.set)
                maxC = max(maxC, supremum(interval(project(Rk(i).timeInterval.set{j}, iC))));
            end
        end
        S = Rk(end).timePoint.set{end};
    end
    Rall{b} = R;
    if isempty(Send), Send = interval(S); else, Send = Send | interval(S); end
    fprintf('  box %d/%d: max C so far %.3f, dose range so far [%.2f, %.2f] mg\n', ...
        b, numel(boxes), maxC, min(Dlo), max(Dhi));
end
tTotal = toc(t);

% Simulations: random points + box corners, dose from the network ---------
V = vertices(X0); V = V(:, randperm(size(V, 2), min(16, size(V, 2))));
x0s = [V, randPoint(X0, nSim)];
traj = cell(size(x0s, 2), 1);
for s = 1:size(x0s, 2)
    x = x0s(:, s); tt = []; xx = []; dd = zeros(nDoses, 1);
    for k = 1:nDoses
        dd(k) = nn.evaluate(P * x);
        x(iA) = x(iA) + dd(k);
        [tk, xk] = ode45(@(tau, y) f(y, 0), [(k-1)*p.ttd, k*p.ttd], x);
        tt = [tt; tk]; xx = [xx; xk]; %#ok<AGROW>
        x = xk(end, :)';
    end
    traj{s} = struct('t', tt, 'x', xx, 'd', dd);
end
maxCsim = max(cellfun(@(z) max(z.x(:, iC)), traj));
allD = cell2mat(cellfun(@(z) z.d, traj, 'UniformOutput', false));

% Verification result -----------------------------------------------------
if maxC < p.C_safe
    res = 'VERIFIED';
elseif maxCsim >= p.C_safe
    res = 'VIOLATED';
else
    res = 'UNKNOWN';
end
fprintf('max C: reachable set <= %.3f, simulations %.3f (C_safe = %g)\n', maxC, maxCsim, p.C_safe);
disp(['Result: ' res ' (' num2str(tTotal) ' s)'])

r = struct('maxC', maxC, 'maxCsim', maxCsim, 'Dmin', min(Dlo), 'Dmax', max(Dhi), ...
    'DminSim', min(allD), 'DmaxSim', max(allD), 'Tend', supremum(Send(iT)), ...
    'WBCend', supremum(Send(iW)), 'res', res, 'time', tTotal);

% Visualization -----------------------------------------------------------
fig = figure('Position', [100 100 900 1000], 'Color', 'w');
theme(fig, 'light');
labels = {'C (\mug/mL)', 'T (\circC)', 'WBC (10^3/\muL)'};
idx = [iC, iT, iW];
for v = 1:3
    subplot(4, 1, v); hold on; box on;
    if v == 1
        yTop = max([1.3*p.C_safe, 1.05*maxC, 1.05*maxCsim]);
        lo = -Inf(n,1); hi = Inf(n,1);
        lo(iC) = 0; hi(iC) = p.C_safe;
        plotOverTime(specification(interval(lo, hi), 'safeSet', ...
            interval(0, tFinal)), iC, 'DisplayName', 'Safe set');
        lo(iC) = p.C_safe; hi(iC) = yTop;
        plotOverTime(specification(interval(lo, hi), 'unsafeSet', ...
            interval(0, tFinal)), iC, 'DisplayName', 'Unsafe set (overdose)');
    end
    useCORAcolors("CORA:contDynamics")
    if numel(Rall) == 1
        plotOverTime(Rall{1}, idx(v), 'DisplayName', 'Reachable set');
    else    % many boxes: plot the interval envelope of their union
        [tb, lob, hib] = envelope(Rall, idx(v));
        fill([tb; flipud(tb)], [lob; flipud(hib)], [0.3 0.55 0.95], ...
            'EdgeColor', [0.3 0.55 0.95], 'DisplayName', ...
            sprintf('Reachable set (union of %d boxes)', numel(Rall)));
    end
    for s = 1:numel(traj)
        h = plot(traj{s}.t, traj{s}.x(:, idx(v)), 'k', 'LineWidth', 0.5);
        if s > 1, h.HandleVisibility = 'off'; else, h.DisplayName = 'Simulations'; end
    end
    if v == 1, ylim([min(0, -0.02*yTop), yTop]); end
    ylabel(labels{v}); xlim([0, tFinal]);
end
subplot(4, 1, 4); hold on; box on;
tk = (0:nDoses-1)' * p.ttd;
for k = 1:nDoses
    h = patch(tk(k) + 0.25*[-1 1 1 -1], [Dlo(k) Dlo(k) Dhi(k) Dhi(k)], [0.55 0.7 0.9], ...
        'EdgeColor', [0.2 0.35 0.6]);
    if k > 1, h.HandleVisibility = 'off'; else, h.DisplayName = 'Reachable dose'; end
end
for s = 1:numel(traj)
    h = plot(tk, traj{s}.d, 'k.', 'MarkerSize', 6);
    if s > 1, h.HandleVisibility = 'off'; else, h.DisplayName = 'Simulated dose'; end
end
ylabel('dose D (mg)'); xlabel('time (h)'); xlim([0, tFinal]);
legend('Location', 'eastoutside'); ax4 = gca;
subplot(4, 1, 1); legend('Location', 'eastoutside'); ax1 = gca;
drawnow; ax4.Position([1 3]) = ax1.Position([1 3]);
title(sprintf('NN controller: %s, scenario: %s', netId, strrep(scen, '_', ' ')), ...
    'Interpreter', 'none');
end
