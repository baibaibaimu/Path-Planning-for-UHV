%% Plot Figure 10 (prototype_354 convergence & planner comparison)
% Verified MATLAB R2020b+ script using exported data in ./data/
clear; clc; close all;

dataDir = fullfile(fileparts(mfilename('fullpath')), 'data');
T_a = readtable(fullfile(dataDir, 'fig10a_prototype_learning.csv'), 'TextType', 'string');
T_b = readtable(fullfile(dataDir, 'fig10b_prototype_comparison.csv'), 'TextType', 'string');

fig = figure('Units', 'inches', 'Position', [1 1 7.2 3.0], 'Color', 'w');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- Colors (restrained IEEE/Origin journal palette) ---
cCharcoal = [0.13 0.13 0.13];
cSteel    = [0.17 0.36 0.52];
cOchre    = [0.69 0.49 0.17];
cSage     = [0.29 0.49 0.35];
cBrick    = [0.65 0.29 0.16];
cSlate    = [0.43 0.47 0.51];
cSilver   = [0.72 0.75 0.78];

%% Panel (a): Training Convergence
ax1 = nexttile(tl, 1);
hold(ax1, 'on');

% Margin-free OT-TD phase shading (36k - 60k)
patch(ax1, [36 60 60 36], [700 700 3850 3850], [0.95 0.96 0.97], ...
    'EdgeColor', 'none', 'HandleVisibility', 'off');
xline(ax1, 36, '--', 'Color', [0.45 0.45 0.45], 'LineWidth', 0.8, 'HandleVisibility', 'off');
text(ax1, 48, 2240, 'Margin-free OT-TD (\lambda_m = 0)', 'FontName', 'Times New Roman', ...
    'FontSize', 7.2, 'HorizontalAlignment', 'center', 'Color', [0.2 0.2 0.2]);

% Reference horizontal lines
milpTime = T_b.mean_completion_time_s(T_b.method == "Offline MILP ref.");
nearTime = T_b.mean_completion_time_s(T_b.method == "Nearest-neighbor");
astarTime = T_b.mean_completion_time_s(T_b.method == "A* coverage");

yline(ax1, milpTime, '--', 'Color', cCharcoal, 'LineWidth', 1.0, ...
    'DisplayName', sprintf('Offline MILP ref. (%.2f s)', milpTime));
yline(ax1, nearTime, '-.', 'Color', cSlate, 'LineWidth', 0.9, ...
    'DisplayName', sprintf('Nearest-neighbor (%.2f s)', nearTime));
yline(ax1, astarTime, ':', 'Color', [0.55 0.55 0.55], 'LineWidth', 1.0, ...
    'DisplayName', sprintf('A* coverage (%.2f s)', astarTime));

seriesCfg = {
    "seed_101",                         cSteel, 'o', '-',  'Proposed (seed 101)';
    "seed_202",                         cOchre, 's', '-',  'Proposed (seed 202)';
    "seed_303",                         cSage,  '^', '-',  'Proposed (seed 303)';
    "pure_rl_no_self_refine_seed_101",  cBrick, 'd', '--', 'Pure-RL w/o self-refine (seed 101)'
};

for k = 1:size(seriesCfg, 1)
    mask = (T_a.series == seriesCfg{k,1}) & (T_a.successes == T_a.trials) & ~isnan(T_a.mean_completion_time_s);
    x = T_a.interactions(mask) / 1000.0;
    y = T_a.mean_completion_time_s(mask);
    plot(ax1, x, y, 'Color', seriesCfg{k,2}, 'Marker', seriesCfg{k,3}, ...
        'LineStyle', seriesCfg{k,4}, 'MarkerSize', 4, 'LineWidth', 1.2, ...
        'MarkerFaceColor', seriesCfg{k,2}, 'DisplayName', seriesCfg{k,5});
end

text(ax1, 30.0, 1880, 'Seed 303 (854.22 s)', 'FontName', 'Times New Roman', 'FontSize', 7.5, 'Color', cCharcoal);
quiver(ax1, 37.0, 1820, 3.0, -930, 0, 'Color', cCharcoal, 'LineWidth', 0.75, 'MaxHeadSize', 0.35, 'HandleVisibility', 'off');

xlim(ax1, [12 62]); ylim(ax1, [700 3850]);
xlabel(ax1, 'Environment interactions (\times 10^3)');
ylabel(ax1, 'Greedy mean completion time (s)');
title(ax1, '(a) Prototype Training Convergence (Full Coverage)', 'FontWeight', 'normal');
set(ax1, 'FontName', 'Times New Roman', 'FontSize', 8, 'Box', 'on', 'TickDir', 'in', ...
    'XGrid', 'on', 'YGrid', 'on', 'GridLineStyle', ':', 'GridAlpha', 0.35, 'LineWidth', 0.7);
legend(ax1, 'Location', 'northeast', 'FontSize', 6.8, 'Box', 'on');

%% Panel (b): Horizontal Bar Comparison
ax2 = nexttile(tl, 2);
hold(ax2, 'on');

nM = height(T_b);
barColors = [cCharcoal; cSteel; cSage; cSlate; cSlate; cOchre; cSlate; cSilver; cBrick];
for i = 1:nM
    b = barh(ax2, i, T_b.mean_completion_time_s(i), 0.60, ...
        'FaceColor', barColors(i,:), 'EdgeColor', cCharcoal, 'LineWidth', 0.6, 'HandleVisibility', 'off');
    val = T_b.mean_completion_time_s(i);
    xTxt = val + 45;
    sTxt = T_b.individual_seeds(i);
    if strlength(sTxt) > 0
        sVals = str2double(split(sTxt, ";"));
        scatter(ax2, sVals, repmat(i, size(sVals)), 18, 'w', 'filled', ...
            'MarkerEdgeColor', cCharcoal, 'LineWidth', 0.75, 'HandleVisibility', 'off');
        xTxt = max([val; sVals]) + 55;
    end
    text(ax2, xTxt, i, sprintf('%.1f', val), 'VerticalAlignment', 'middle', ...
        'FontName', 'Times New Roman', 'FontSize', 7.5);
end

% Legend entry for seed markers
scatter(ax2, nan, nan, 18, 'w', 'filled', 'MarkerEdgeColor', cCharcoal, 'LineWidth', 0.75, 'DisplayName', 'Individual seeds');

set(ax2, 'YTick', 1:nM, 'YTickLabel', T_b.method, 'YDir', 'reverse', ...
    'FontName', 'Times New Roman', 'FontSize', 7.5, 'Box', 'on', 'TickDir', 'in', ...
    'XGrid', 'on', 'GridLineStyle', ':', 'GridAlpha', 0.35, 'LineWidth', 0.7);
xlim(ax2, [0 2650]);
xlabel(ax2, 'Mean completion time (s)');
title(ax2, '(b) Single-Hall Planner Comparison', 'FontWeight', 'normal');
legend(ax2, 'Location', 'northeast', 'FontSize', 7, 'Box', 'on');

%% Export vector PDF & EPS
outDir = fileparts(mfilename('fullpath'));
exportgraphics(fig, fullfile(outDir, 'fig_phase1_learning_matlab.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(outDir, 'fig_phase1_learning_matlab.eps'), 'ContentType', 'vector');
disp('Exported fig_phase1_learning_matlab.pdf and .eps');
