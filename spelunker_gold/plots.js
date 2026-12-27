// plots.js: draws the plots with Plotly (https://plotly.com/javascript).
//
// plots.py calls these functions:
//   drawPlots(plots, part)    make all plots
//   showPart(part, reset)     show another part of the visit
//   moveMarker(time, values)  move the line that shows the current frame
//
// Times are Modified Julian Dates (MJD).

// Heights and widths in pixels
const PANEL_HEIGHT = 62;    // the least height of a plot
const ROW_HEIGHT = 17;      // a row with events
const LEFT = 185;           // room for the names and the numbers
const TOP = 30;             // room for Plotly's buttons
const BOTTOM = 50;          // room for the time axis
const NAME_HEIGHT = 34;     // a name with its value, in the combined plot

// The combined plot shows every line as its distance from its own median, in σ (how much it
// usually varies). It starts with this height. Any more, and a lost star would flatten all lines.
const MOST_SIGMAS = 10;
const STEP = 1.5;           // how much one click on plus or minus zooms

const plot = document.getElementById("plot");
const marker = document.getElementById("marker");
const values = document.getElementById("values");
const buttons = document.getElementById("buttons");

let bridge = null;    // the functions in Python that we can call
let plots = null;     // what to draw, from plots.py
let part = null;      // the points of the visible part, from plots.py
let now = null;       // the time of the current frame
let heights = new Map();  // the height scales that the user chose: name of the plot -> [low, high]
let connected = false;  // do we listen to the plot yet?

new QWebChannel(qt.webChannelTransport, (channel) => { bridge = channel.objects.bridge; });

const SETTINGS = {
  displaylogo: false,
  doubleClick: false,  // we do that ourselves, see listen()
  doubleClickDelay: 500,  // the most time between two clicks, in milliseconds
  // The last one would send the plot to a website.
  modeBarButtonsToRemove: ["resetScale2d", "autoScale2d", "select2d", "lasso2d", "sendChartToCloud"],
  modeBarButtonsToAdd: [{
    name: "home",
    title: "Show the whole visit",
    icon: Plotly.Icons.home,
    click: () => bridge.on_whole(),
  }],
};


// Makes one shape out of many (start, end) spans. One shape for each is much slower.
//
// A path is a drawing in letters: M moves the pen, V draws up or down, H draws sideways,
// and Z closes the shape. Upwards, 0 is the bottom of all plots, and "top" is where the
// event rows start.
function makeBand({ color, opacity, spans }, top) {
  return {
    type: "path",
    path: spans.map(([start, end]) => `M${start},0V${top}H${end}V0Z`).join(""),
    yref: "paper",
    layer: "below",  // behind the data
    opacity,
    fillcolor: color,
    line: { color, width: 1 },  // so that a very short span is still visible
  };
}


// Makes the marks of one event row.
function makeRow({ name, color, spans }, height) {
  const x = [];
  const y = [];
  for (const [start, end] of spans) {
    x.push(start, end, null);  // null: don't connect it to the next one
    y.push(height, height, null);
  }
  return {
    x, y, name,
    mode: "lines+markers",
    line: { color, width: 11 },
    marker: { symbol: "line-ns", size: 11, line: { color, width: 2 } },  // a small upright line
    yaxis: "y",
    hoverinfo: "x+name",
  };
}


// Makes the plus and minus buttons of one plot.
function makeButtons(number, top) {
  const group = document.createElement("div");
  group.className = "buttons";
  group.style.top = `${top + 3}px`;
  for (const [text, title, size] of [["+", "Zoom in on this plot", 1 / STEP], ["−", "Zoom out", STEP]]) {
    const button = document.createElement("button");
    button.textContent = text;
    button.title = title;
    button.onclick = () => zoomHeight(number, size);
    // Don't select the button, or the space bar would press it instead of playing.
    button.onmousedown = (event) => event.preventDefault();
    group.append(button);
  }
  return group;
}


// Makes the height scale of one plot larger or smaller. The middle of the visible data stays
// where it is on the screen, so that the line can't disappear.
function zoomHeight(number, size) {
  const axis = `yaxis${number + 2}`;
  const [low, high] = plot._fullLayout[axis].range;
  const centre = part.lines[number].centre;
  Plotly.relayout(plot, { [`${axis}.range`]: [centre + (low - centre) * size, centre + (high - centre) * size] });
}


// The name under which we remember the height scale of a plot.
function heightName(number) {
  return plots.combined ? "combined" : plots.series[number].name;
}


// The height scale that a plot has before the user changes it.
function usualHeight(number) {
  if (plots.combined) return [-MOST_SIGMAS, MOST_SIGMAS];
  return [...plots.series[number].height];  // a copy, because Plotly changes it when the user zooms
}


// Makes all plots.
function drawPlots(newPlots, newPart) {
  if (plots === null || plots.visit !== newPlots.visit) heights.clear();
  plots = newPlots;
  part = newPart;
  draw();
}


function draw() {
  if (plots === null) return;
  const { series, rows, bands, dark, visit, combined } = plots;
  const text = dark ? "#efefef" : "#191919";
  const background = dark ? "#000000" : "#ffffff";
  const lines = dark ? "#262626" : "#e6e6e6";

  // Use the whole window. If there are too many plots for that, the page scrolls.
  const rowsHeight = ROW_HEIGHT * rows.length + 6;
  const least = combined ? Math.max(300, NAME_HEIGHT * series.length) : PANEL_HEIGHT * series.length;
  const height = Math.max(window.innerHeight, TOP + BOTTOM + rowsHeight + least);
  // Show the scrollbar only if it is needed. This comes first, because it changes the width.
  document.documentElement.style.overflowY = height > window.innerHeight ? "scroll" : "hidden";
  const inside = height - TOP - BOTTOM;
  const panels = combined ? Math.min(1, series.length) : series.length;  // how many plots
  const panelHeight = (inside - rowsHeight) / panels;

  const traces = rows.map((row, i) => makeRow(row, rows.length - i - 0.5));
  const layout = {
    width: document.documentElement.clientWidth,
    height,
    margin: { l: LEFT, r: 12, t: TOP, b: BOTTOM },
    paper_bgcolor: background,
    plot_bgcolor: background,
    font: { family: "system-ui, sans-serif", size: 12, color: text },
    showlegend: false,
    separators: ".",  // a point for decimals, and no commas in large numbers
    hovermode: "x",
    hoverdistance: -1,  // react to the mouse everywhere, also far from a point
    dragmode: "zoom",
    uirevision: visit,  // while this stays the same, Plotly keeps the chosen tool, such as Pan
    shapes: bands.filter((band) => band.spans.length > 0)
      .map((band) => makeBand(band, 1 - rowsHeight / inside)),
    annotations: [],
    xaxis: {
      range: part.zoom,
      uirevision: Math.random(),  // but plots.py decides which time is visible
      title: { text: "Time (MJD)" },
      anchor: "free",  // put the time axis at the very bottom, not on a plot
      position: 0,
      showgrid: false,
      zeroline: false,
      linecolor: lines,
      exponentformat: "none",
      nticks: 8,
      hoverformat: ".7f",
    },
    yaxis: {
      domain: [1 - rowsHeight / inside, 1],
      range: [0, rows.length],
      fixedrange: true,  // can't be zoomed
      tickvals: rows.map((_, i) => rows.length - i - 0.5),
      ticktext: rows.map((row) => row.name),
      showgrid: false,
      zeroline: false,
    },
  };

  values.replaceChildren();  // remove the old ones
  buttons.replaceChildren();
  for (let i = 0; i < panels; i++) {
    // Plotly calls the axes y, y2, y3... y is for the event rows, so the plots start at y2.
    const top = 1 - (rowsHeight + i * panelHeight) / inside;
    layout[`yaxis${i + 2}`] = {
      domain: [top - (panelHeight - 6) / inside, top],  // 6 pixels between the plots
      range: [...(heights.get(heightName(i)) ?? usualHeight(i))],
      uirevision: Math.random(),  // we remember the height scales ourselves, in "heights"
      gridcolor: lines,
      zeroline: false,
      nticks: combined ? 10 : 4,
      ticksuffix: combined ? "σ" : "",
      exponentformat: "none",
    };
    if (!combined) buttons.append(makeButtons(i, TOP + rowsHeight + i * panelHeight));
  }

  series.forEach((one, i) => {
    // Where the name goes: at its own plot, or below the previous name
    const top = 1 - (rowsHeight + i * (combined ? NAME_HEIGHT : panelHeight)) / inside;
    layout.annotations.push({
      text: `<b>${one.name}</b>`,
      font: { color: one.color },
      xref: "paper", yref: "paper", x: 0, y: top,
      xanchor: "left", yanchor: "top", xshift: 8 - LEFT,
      borderpad: 0, showarrow: false,
    });
    traces.push({
      ...part.lines[i],
      name: one.name,
      yaxis: combined ? "y2" : `y${i + 2}`,
      mode: "lines",
      line: { color: one.color, width: 1 },
      hovertemplate: combined ? `${one.name}: %{y:.2f}<extra></extra>` : `%{y:.${one.digits}~g}<extra></extra>`,
    });

    const value = document.createElement("div");
    value.className = "value";
    value.style.color = one.color;
    value.style.top = `${TOP + (1 - top) * inside + 17}px`;
    values.append(value);
  });

  document.body.className = dark ? "dark" : "";
  document.documentElement.style.colorScheme = dark ? "dark" : "light";  // the color of the scrollbar
  marker.style.background = text;
  marker.style.top = `${TOP + rowsHeight}px`;
  marker.style.height = `${inside - rowsHeight}px`;

  // react() draws the plot, or changes only what is different if there already is one.
  Plotly.react(plot, traces, layout, SETTINGS);
  listen();
  placeMarker();
}


// Shows another part of the visit. If "reset" is true, the plots also get their usual heights.
function showPart(newPart, reset) {
  part = newPart;
  if (plots === null) return;
  const change = { "xaxis.range": part.zoom };
  if (reset) {
    heights.clear();
    const panels = plots.combined ? Math.min(1, plots.series.length) : plots.series.length;
    for (let i = 0; i < panels; i++) change[`yaxis${i + 2}.range`] = usualHeight(i);
  }
  // The event rows are drawn first, so the numbers of our lines start after them.
  const numbers = part.lines.map((_, i) => plots.rows.length + i);
  const points = { x: part.lines.map((line) => line.x), y: part.lines.map((line) => line.y) };
  if (numbers.length > 0) Plotly.update(plot, points, change, numbers);
  else Plotly.relayout(plot, { "xaxis.range": part.zoom });
}


// Moves the line that shows the current frame. This doesn't bother Plotly, so it is fast.
function moveMarker(time, texts) {
  now = time;
  texts.forEach((text, i) => { if (values.children[i]) values.children[i].textContent = text; });
  placeMarker();
}


function placeMarker() {
  if (now === null || !plot._fullLayout) return;
  const axis = plot._fullLayout.xaxis;
  const x = axis.l2p(now);  // from a time to pixels
  marker.style.display = x >= 0 && x <= axis._length ? "block" : "none";
  marker.style.transform = `translateX(${axis._offset + x}px)`;
}


// Tells Python what the user does with the plot.
function listen() {
  if (connected) return;
  connected = true;

  plot.on("plotly_relayout", (change) => {
    const start = change["xaxis.range[0]"];
    if (start !== undefined) bridge.on_zoom(start, change["xaxis.range[1]"]);
    // Remember the height scales that changed. Their names look like yaxis3.range[0].
    for (const name of Object.keys(change)) {
      const axis = name.match(/^yaxis(\d+)\.range/);
      if (axis) heights.set(heightName(axis[1] - 2), [...plot._fullLayout[`yaxis${axis[1]}`].range]);
    }
  });
  plot.on("plotly_doubleclick", () => bridge.on_whole());
  plot.on("plotly_click", ({ event }) => {
    // Use the exact place of the mouse, because not every frame is drawn.
    const axis = plot._fullLayout.xaxis;
    bridge.on_click(axis.p2l(event.clientX - plot.getBoundingClientRect().left - axis._offset));
  });
  // The line has to follow while the user drags, and after every drawing.
  plot.on("plotly_relayouting", placeMarker);
  plot.on("plotly_afterplot", placeMarker);
}


// Shows the buttons of the plot that the mouse is over, and hides the others.
document.addEventListener("mousemove", (event) => {
  const y = event.clientY - plot.getBoundingClientRect().top;
  [...buttons.children].forEach((group, i) => {
    const axis = plot._fullLayout[`yaxis${i + 2}`];
    group.classList.toggle("show", y >= axis._offset && y <= axis._offset + axis._length);
  });
});
document.documentElement.addEventListener("mouseleave", () => {
  for (const group of buttons.children) group.classList.remove("show");
});


window.addEventListener("resize", draw);
