"""Отчёт NDT с локальными интерактивными графиками и PNG."""

from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

BLUE, GREEN, ORANGE = "#2364d2", "#168256", "#dd7324"


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def scatter(points, title, color, size=2, mode="markers"):
    step = max(1, int(np.ceil(len(points) / 80_000)))
    points = points[::step]
    return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], name=title, mode=mode,
                        marker={"size": size, "color": color}, line={"width": 5, "color": color})


def write_page(output, title, intro, figures):
    parts = [figure.to_html(full_html=False, include_plotlyjs=(i == 0),
                            config={"displaylogo": False, "responsive": True}) for i, figure in enumerate(figures)]
    html = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>""" + escape(title) + """</title>
<style>body{margin:0;background:#f5f7fa;color:#172438;font:17px/1.6 'Segoe UI',sans-serif}
main{max-width:1180px;margin:auto;padding:26px 18px;box-sizing:border-box}h1{font-size:30px;line-height:1.2}
section{background:white;border:1px solid #e0e6ee;border-radius:12px;margin:22px 0;padding:10px;min-width:0}
.table{overflow-x:auto;max-width:100%}table{border-collapse:collapse;min-width:720px;width:100%}
td,th{text-align:left;padding:9px;border-bottom:1px solid #ddd}th{background:#eaf0f8}
.js-plotly-plot{max-width:100%}a{color:#2364d2}</style></head><body><main><h1>""" + escape(title) + "</h1>" + intro
    html += "".join("<section>" + part + "</section>" for part in parts) + "</main></body></html>"
    (output / "report.html").write_text(html, encoding="utf-8")


def report(output, map_points, scan, initial, final, rows, trajectory):
    before = transform(scan, initial)
    center = initial[:3, 3]
    keep = np.all(np.abs(map_points[:, :2] - center[:2]) < 55, axis=1)
    local_map = map_points[keep]
    pair = go.Figure([scatter(local_map, "Карта PCD", "#a0aebb", 1.5), scatter(before, "Начальная поза", ORANGE)])
    if final is not None:
        trace = scatter(transform(scan, final), "После NDT", BLUE)
        trace.visible = False
        pair.add_trace(trace)
        pair.update_layout(updatemenus=[{"type": "buttons", "direction": "right", "x": 0, "y": 1.08,
            "buttons": [
                {"label": "До NDT", "method": "restyle", "args": [{"visible": [True, True, False]}]},
                {"label": "После NDT", "method": "restyle", "args": [{"visible": [True, False, True]}]},
            ]}])
    pair.update_layout(title="Облако автомобиля на готовой карте", template="plotly_white", height=640,
                        margin={"l": 45, "r": 45, "b": 70, "t": 95}, legend={"orientation": "h"},
                        scene={"aspectmode": "data", "xaxis": {"title": "X карты, м", "nticks": 4},
                               "yaxis": {"title": "Y карты, м", "nticks": 4}, "zaxis": {"title": "Z, м", "nticks": 3},
                               "camera": {"eye": {"x": 1.7, "y": 1.7, "z": 1.5}}})
    overview = go.Figure([scatter(map_points, "Town01", "#9baabd", 1), scatter(center.reshape(1, 3), "Начальное положение", ORANGE, 7)])
    overview.update_layout(title="Глобальная карта Town01", template="plotly_white", height=500,
                            scene={"aspectmode": "data", "xaxis_title": "X, м", "yaxis_title": "Y, м", "zaxis_title": "Z, м"})
    figures = [pair, overview]
    intro = "<p>Карта загружена из Town01.pcd. Вращайте облака мышью и приближайте колёсиком. Прореживание карты на рисунке используется только для отображения.</p>"
    if rows:
        intro += "<p>Результат сравнивается с записанной оценкой Autoware. Начальная поза задаётся в cases.json; последующие опорные позы используются только для оценки.</p>"
        if trajectory is None:
            intro += "<div class='table'><table><tr><th>Случай</th><th>Ячейка, м</th><th>До, м</th><th>После, м</th><th>Угол после, °</th><th>Converged</th><th>Итераций</th><th>NDT, с</th></tr>"
            for row in rows:
                intro += (f"<tr><td>{escape(row['case'])}</td><td>{row['resolution_m']:g}</td><td>{row['initial_difference_m']:.2f}</td>"
                          f"<td>{row['final_difference_m']:.3f}</td><td>{row['final_angle_deg']:.2f}</td><td>{row['converged']}</td>"
                          f"<td>{row['iterations']}</td><td>{row['ndt_seconds']:.3f}</td></tr>")
            intro += "</table></div><p>Флаг converged описывает остановку оптимизатора. Оцените также совмещение облака и расхождение положения.</p>"
        else:
            positions, reference = trajectory["poses"][:, :3, 3], trajectory["reference"][:, :3, 3]
            times = (trajectory["timestamps_ns"] - trajectory["timestamps_ns"][0]) * 1e-9
            errors = np.array([row["final_difference_m"] for row in rows])
            intro += f"<p>{len(rows)} кадров. RMSE расхождения положения <b>{np.sqrt(np.mean(errors**2)):.3f} м</b>. Неподтверждённых сходимостей {sum(not row['converged'] for row in rows)}.</p>"
            route = go.Figure([go.Scatter(x=positions[:, 0], y=positions[:, 1], mode="lines", name="NDT", line={"color": BLUE}),
                               go.Scatter(x=reference[:, 0], y=reference[:, 1], mode="lines", name="Autoware", line={"color": GREEN, "dash": "dash"})])
            route.update_layout(title="Траектория в системе глобальной карты", template="plotly_white",
                                  xaxis_title="X, м", yaxis_title="Y, м", yaxis={"scaleanchor": "x", "scaleratio": 1}, height=500)
            differences = go.Figure(go.Scatter(x=times, y=errors, mode="lines", name="Расхождение", line={"color": ORANGE}))
            differences.update_layout(title="Расхождение положения с Autoware", template="plotly_white",
                                        xaxis_title="Время симуляции, с", yaxis_title="Расхождение, м")
            figures.extend([route, differences])
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
            axes[0].plot(positions[:, 0], positions[:, 1], color=BLUE, label="NDT")
            axes[0].plot(reference[:, 0], reference[:, 1], color=GREEN, linestyle="--", label="Autoware")
            axes[0].set(xlabel="X, м", ylabel="Y, м", title="Траектории", aspect="equal")
            axes[0].legend()
            axes[1].plot(times, errors, color=ORANGE)
            axes[1].set(xlabel="Время симуляции, с", ylabel="Расхождение, м", title="Сравнение с Autoware")
            fig.savefig(output / "trajectory.png", dpi=150)
            plt.close(fig)
    else:
        intro += "<p>В предварительном просмотре скан показан по записанной позе Autoware, чтобы увидеть участок карты. NDT здесь ещё не запускался.</p>"
    write_page(output, "Локализация NDT · Town01", intro, figures)
    if final is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
        for ax, cloud, title in zip(axes, [before, transform(scan, final)], ["До NDT", "После NDT"]):
            ax.scatter(local_map[:, 0], local_map[:, 1], color="#b3bec9", s=1, label="Карта")
            ax.scatter(cloud[:, 0], cloud[:, 1], color=ORANGE if title == "До NDT" else BLUE, s=2, label="Скан")
            ax.set(xlabel="X карты, м", ylabel="Y карты, м", title=title, aspect="equal",
                   xlim=(center[0] - 25, center[0] + 25), ylim=(center[1] - 25, center[1] + 25))
            ax.legend(markerscale=4)
        fig.savefig(output / "alignment.png", dpi=150)
        plt.close(fig)
