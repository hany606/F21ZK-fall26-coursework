% run_experiments - open-loop reachability of the oral (Bateman) PK/PD model
%    for the "patient will not overdose" property (report Sect. 5.1-5.2,
%    Table 3, Fig. 3). The controller is abstracted as an interval: any dose
%    D in U may be given every ttd hours. Runs four experiments and saves one
%    figure per run to results/ and a summary table to results/summary.csv.
%    Requires CORA on the path (see setup_cora.m).
%
%    Model: x = [A; C; T; WBC], A = drug amount in gut (mg)
%       dA/dt   = -Ka*A
%       dC/dt   =  Ka*A/Vd - Ke*C
%       dT/dt   = k_inf_T - b_temp*C - k_home_T*(T - T_set)
%       dWBC/dt = k_inf_W - c_wbc*C  - k_home_W*(WBC - WBC_set)
%       every ttd hours a dose D in U is added: A <- A + D
%
%    Unsafe set (overdose): C >= C_safe

% ------------------------------ BEGIN CODE -------------------------------

outDir = fullfile(fileparts(mfilename('fullpath')), 'results');
if ~isfolder(outDir), mkdir(outDir); end

% experiments: file name, C0 (ug/mL), dose set U (mg), absorption rate Ka (1/h)
experiments = { 'pre-dosed_aggressive',    10, interval(0, 1500), 4.5;
                'naive_moderate',           0, interval(0, 700),  4.5;
                'high-conc_conservative',  20, interval(0, 300),  4.5;
                'naive_moderate_slow-abs',  0, interval(0, 700),  1.0 };

rows = {};
for e = 1:size(experiments, 1)
    [res, maxC, maxCsim, tTotal, fig] = reach_oral(experiments{e, 2}, experiments{e, 3}, experiments{e, 4});
    exportgraphics(fig, fullfile(outDir, [experiments{e, 1} '.png']), ...
        'BackgroundColor', 'white', 'Resolution', 150);
    close(fig);
    rows(end+1, :) = {experiments{e, 2}, supremum(experiments{e, 3}), experiments{e, 4}, ...
        maxC, maxCsim, res, tTotal}; %#ok<SAGROW>
end

summary = cell2table(rows, 'VariableNames', ...
    {'C0', 'Dmax', 'Ka', 'maxC_reach', 'maxC_sim', 'result', 'time_s'});
disp(summary)
writetable(summary, fullfile(outDir, 'summary.csv'));


function [res, maxC, maxCsim, tTotal, fig] = reach_oral(C0, D, Ka)
% reach_oral - reachability analysis of the oral model from C0 with doses
%    in D and absorption rate Ka (smaller Ka = slower absorption from gut)

disp("BENCHMARK: Antibiotic dosing (oral) C0 = " + C0 + ", Ka = " + Ka)
rng(1)

setup_cora();

% Parameters --------------------------------------------------------------

p.Ka = Ka;           % absorption rate (1/h)
p.Ke = 3.5;          % elimination rate (1/h)
p.Vd = 10;           % volume of distribution (L)
p.C_safe = 30;       % toxic concentration threshold (ug/mL)
p.ttd = 2;           % time between doses (h)
p.b_temp = 0.005;    % drug effect on temperature
p.c_wbc = 0.02;      % drug effect on WBC
p.k_inf_T = 0.08;    % infection-driven temperature rise rate
p.k_home_T = 0.12;   % homeostatic temperature correction rate
p.k_inf_W = 0.12;    % infection-driven WBC rise rate
p.k_home_W = 0.04;   % homeostatic WBC correction rate
p.T_set = 37.0;      % temperature setpoint (degC)
p.WBC_set = 8.0;     % WBC setpoint (thousand/uL)

nDoses = 12;         % 24 h
nSim = 20;
tFinal = nDoses * p.ttd;
x0 = [C0; 39.25; 16];

% Reachability Settings ---------------------------------------------------

options.timeStep = 0.01;
options.alg = 'lin';
options.tensorOrder = 2;
options.taylorTerms = 4;
options.zonotopeOrder = 50;

% System Dynamics ---------------------------------------------------------

f = @(x, u) [ -p.Ka*x(1);
              p.Ka*x(1)/p.Vd - p.Ke*x(2);
              p.k_inf_T - p.b_temp*x(2) - p.k_home_T*(x(3) - p.T_set);
              p.k_inf_W - p.c_wbc*x(2)  - p.k_home_W*(x(4) - p.WBC_set)];
% one system name per Ka: CORA caches the generated derivatives by name
sysName = ['pkpd_oral_Ka' strrep(num2str(Ka), '.', 'p')];
sys = nonlinearSys(sysName, f, 4, 1);   % u is unused
iC = 2; iT = 3; iW = 4;
n = 4;
% first dose at t = 0 goes into the gut compartment
X0 = cartProd(D, interval(x0));
% dose added at every later dosing instant: A <- A + D, D in U
resetDose = zonotope(cartProd(D, interval(zeros(3,1))));

% Reachability Analysis (one dosing period at a time) ---------------------

t = tic;
R = [];
Rinit = zonotope(X0);
maxC = -Inf;
for k = 1:nDoses
    params.tStart = (k-1) * p.ttd;
    params.tFinal = k * p.ttd;
    params.R0 = Rinit;
    params.U = zonotope(0);
    Rk = reach(sys, params, options);
    R = add(R, Rk);

    for i = 1:length(Rk)
        for j = 1:length(Rk(i).timeInterval.set)
            S = interval(project(Rk(i).timeInterval.set{j}, iC));
            maxC = max(maxC, supremum(S));
        end
    end

    Rinit = Rk(end).timePoint.set{end} + resetDose;
end
tTotal = toc(t);

% Simulations (random doses from U, first one always the largest dose) ----

traj = cell(nSim, 1);
for s = 1:nSim
    x = randPoint(X0);
    if s == 1
        x(1) = supremum(D);
    end
    tt = []; xx = [];
    for k = 1:nDoses
        if s == 1
            d = supremum(D);
        else
            d = randPoint(D);
        end
        if k > 1
            x(1) = x(1) + d;
        end
        [tk, xk] = ode45(@(tau, y) f(y, d), [(k-1)*p.ttd, k*p.ttd], x);
        tt = [tt; tk]; xx = [xx; xk]; %#ok<AGROW>
        x = xk(end,:)';
    end
    traj{s} = struct('t', tt, 'x', xx);
end
maxCsim = max(cellfun(@(z) max(z.x(:,iC)), traj));

% Verification result -----------------------------------------------------

if maxC < p.C_safe
    res = 'VERIFIED';
elseif maxCsim >= p.C_safe
    res = 'VIOLATED';
else
    res = 'UNKNOWN';
end
fprintf('max C: reachable set <= %.3f, simulations %.3f (C_safe = %g)\n', ...
    maxC, maxCsim, p.C_safe);
disp(['Result: ' res ' (' num2str(tTotal) ' s)'])

% Visualization -----------------------------------------------------------

fig = figure('Position', [100 100 900 800], 'Color', 'w');
theme(fig, 'light');
labels = {'C (\mug/mL)', 'T (\circC)', 'WBC (10^3/\muL)'};
idx = [iC, iT, iW];
for v = 1:3
    subplot(3, 1, v); hold on; box on;
    if v == 1
        yTop = max([1.3*p.C_safe, 1.05*maxC, 1.05*maxCsim]);
        lb = -Inf(n,1); ub = Inf(n,1);
        lb(iC) = 0; ub(iC) = p.C_safe;
        plotOverTime(specification(interval(lb, ub), 'safeSet', ...
            interval(0, tFinal)), iC, 'DisplayName', 'Safe set');
        lb(iC) = p.C_safe; ub(iC) = yTop;
        plotOverTime(specification(interval(lb, ub), 'unsafeSet', ...
            interval(0, tFinal)), iC, 'DisplayName', 'Unsafe set (overdose)');
    end
    useCORAcolors("CORA:contDynamics")
    plotOverTime(R, idx(v), 'DisplayName', 'Reachable set');
    for s = 1:nSim
        h = plot(traj{s}.t, traj{s}.x(:, idx(v)), 'k', 'LineWidth', 0.5);
        if s > 1, h.HandleVisibility = 'off'; else, h.DisplayName = 'Simulations'; end
    end
    if v == 1
        ylim([min(0, -0.02*yTop), yTop]);
    end
    ylabel(labels{v});
    xlim([0, tFinal]);
end
xlabel('time (h)');
subplot(3, 1, 1); legend('Location', 'eastoutside');
title(sprintf('C_0 = %g \\mug/mL, U = [%g, %g] mg, K_a = %g h^{-1}', ...
    C0, infimum(D), supremum(D), Ka), ...
    'Interpreter', 'tex');

end

% ------------------------------ END OF CODE ------------------------------
