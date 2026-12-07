%% Plot Figure 12 (Multi-hall generalization & CPU planning speed)
% Verified MATLAB R2020b+ script using exported data in ./data/
clear; clc; close all;

dataDir = fullfile(fileparts(mfilename('fullpath')), 'data');
T_reg = readtable(fullfile(dataDir, 'fig12a_regression_by_map.csv'), 'TextType', 'string');
T_str = readtable(fullfile(dataDir, 'fig12b_stress_by_map.csv'), 'TextType', 'string');
T_spd = readtable(fullfile(dataDir, 'fig12c_speed_vs_time.csv'), 'TextType', 'string');

fig = figure('Units', 'inches', 'Position', [1 1 7.2 5.15], 'Color', 'w');
tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

cCharcoal = [0.13 0.13 0.13];
cSteel    = [0.17 0.36 0.52];
cSage     = [0.29 0.49 0.35];
cSilver   = [0.72 0.75 0.78];
cBrick    = [0.65 0.29 0.16];
cOchre    = [0.69 0.49 0.17];
cSlate    = [0.43 0.47 0.51];

%% Panel (a): 9 Held-Out Regression Maps (top spanning 2 columns)
ax1 = nexttile(tl, 1, [1 2]);
Y_reg = [T_reg.proposed_selected_s, T_reg.nearest_s, T_reg.astar_coverage_s, T_reg.time_greedy_s];
b1 = bar(ax1, Y_reg, 'grouped', 'BarWidth', 0.82, 'EdgeColor', cCharcoal, 'LineWidth', 0.45);
bColors = {cSteel, cSage, cSilver, cBrick};
for j = 1:4, b1(j).FaceColor = bColors{j}; end

xLabels1 = compose("%s (%d)", strrep(T_reg.map, "_", "\_"), T_reg.cells);
set(ax1, 'XTick', 1:height(T_reg), 'XTickLabel', xLabels1, 'XTickLabelRotation', 15, ...
    'FontName', 'Times New Roman', 'FontSize', 7.5, 'Box', 'on', 'TickDir', 'in', ...
    'YGrid', 'on', 'GridLineStyle', ':', 'GridAlpha', 0.35, 'LineWidth', 0.7);
ylim(ax1, [0 4550]);
ylabel(ax1, 'Mean completion time (s)');
title(ax1, '(a) Held-Out Regression Maps (Mean: 1,607.69 s vs. 1,811.66-1,973.22 s)', 'FontWeight', 'normal');
legend(ax1, {'Proposed RL (selected)', 'Nearest-neighbor', 'A* coverage', 'Time-greedy'}, ...
    'Location', 'northwest', 'NumColumns', 4, 'FontSize', 7.0, 'Box', 'on');

%% Panel (b): 4 Independent Stress Maps
ax2 = nexttile(tl, 3);
Y_str = [T_str.proposed_selected_s, T_str.nearest_s, T_str.astar_coverage_s, T_str.time_greedy_s];
b2 = bar(ax2, Y_str, 'grouped', 'BarWidth', 0.82, 'EdgeColor', cCharcoal, 'LineWidth', 0.45);
for j = 1:4, b2(j).FaceColor = bColors{j}; end

xLabels2 = compose("%s (%d)", strrep(T_str.map, "stress_", ""), T_str.cells);
xLabels2 = strrep(xLabels2, "_", "\_");
set(ax2, 'XTick', 1:height(T_str), 'XTickLabel', xLabels2, 'XTickLabelRotation', 15, ...
    'FontName', 'Times New Roman', 'FontSize', 7.3, 'Box', 'on', 'TickDir', 'in', ...
    'YGrid', 'on', 'GridLineStyle', ':', 'GridAlpha', 0.35, 'LineWidth', 0.7);
ylim(ax2, [0 4600]);
ylabel(ax2, 'Mean completion time (s)');
title(ax2, '(b) Independent Stress Maps (672-835 cells)', 'FontWeight', 'normal');
text(ax2, 0.5, 0.93, 'STRESS16 paired win rate: 48/48 (100%)', 'Units', 'normalized', ...
    'HorizontalAlignment', 'center', 'FontName', 'Times New Roman', 'FontSize', 7.2, 'Color', cCharcoal);

%% Panel (c): Planning Speed vs. Completion Time
ax3 = nexttile(tl, 4);
hold(ax3, 'on');
set(ax3, 'XScale', 'log');

for i = 1:height(T_spd)
    wx = T_spd.cpu_wall_s_per_ep(i);
    ty = T_spd.mean_completion_time_s(i);
    lbl = T_spd.label(i);
    isReg = (T_spd.suite(i) == "Reg-198");
    
    if contains(lbl, "Proposed (sel."), mk = 'o'; col = cSteel;
    elseif contains(lbl, "Proposed (final)"), mk = 's'; col = cSage;
    elseif contains(lbl, "A*"), mk = '^'; col = cOchre;
    elseif contains(lbl, "Time-greedy"), mk = 'd'; col = cBrick;
    else, mk = 'v'; col = cSlate;
    end
    
    if isReg
        scatter(ax3, wx, ty, 38, col, mk, 'filled', 'MarkerEdgeColor', col, 'LineWidth', 1.1, 'HandleVisibility', 'off');
    else
        scatter(ax3, wx, ty, 38, 'w', mk, 'MarkerEdgeColor', col, 'LineWidth', 1.2, 'HandleVisibility', 'off');
    end
    text(ax3, wx * 1.08, ty + 65, lbl, 'FontName', 'Times New Roman', 'FontSize', 6.5, 'Color', cCharcoal);
end

scatter(ax3, nan, nan, 36, cSteel, 'o', 'filled', 'DisplayName', 'Held-out Reg. (filled)');
scatter(ax3, nan, nan, 36, 'w', 'o', 'MarkerEdgeColor', cSteel, 'LineWidth', 1.2, 'DisplayName', 'Stress-16 (hollow)');

xlim(ax3, [0.06 30]); ylim(ax3, [1320 3920]);
xlabel(ax3, 'CPU planning wall-clock time (s/ep, log)');
ylabel(ax3, 'Mean completion time (s)');
title(ax3, '(c) Planning Speed vs. Route Time', 'FontWeight', 'normal');
set(ax3, 'FontName', 'Times New Roman', 'FontSize', 7.5, 'Box', 'on', 'TickDir', 'in', ...
    'XGrid', 'on', 'YGrid', 'on', 'GridLineStyle', ':', 'GridAlpha', 0.35, 'LineWidth', 0.7);
legend(ax3, 'Location', 'east', 'FontSize', 6.8, 'Box', 'on');

%% Export vector PDF & EPS
outDir = fileparts(mfilename('fullpath'));
exportgraphics(fig, fullfile(outDir, 'fig_multimap_generalization_matlab.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(outDir, 'fig_multimap_generalization_matlab.eps'), 'ContentType', 'vector');
disp('Exported fig_multimap_generalization_matlab.pdf and .eps');
