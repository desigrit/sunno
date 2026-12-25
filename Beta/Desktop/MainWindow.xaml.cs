using Microsoft.Win32;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Threading;

namespace SunnoBeta;

public partial class MainWindow : Window
{
    private sealed record Method(string id, string name, string detail, string engine);
    private static readonly string Home = AppContext.BaseDirectory;
    private static readonly string Engine = Path.Combine(Home, "engine");
    private static readonly string Profile = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Sunno Beta");
    private readonly List<Method> methods = JsonSerializer.Deserialize<List<Method>>(
        File.ReadAllText(Path.Combine(Engine, "Beta", "methods.json")))!;
    private readonly HashSet<string> included = new();
    private readonly Dictionary<int, TextBlock> lines = new();
    private readonly string[] suites = ["quick", "full", "endurance"];
    private Method current;
    private Process? job;
    private bool ready, paused, stopping, failed, following = true;
    private int cleared;
    private string? interviews, report;
    private bool IsCompare => Compare.IsChecked == true;
    private static Visibility Show(bool value) => value ? Visibility.Visible : Visibility.Collapsed;

    public MainWindow()
    {
        InitializeComponent();
        current = methods[0];
        Palette();
        SystemEvents.UserPreferenceChanged += PreferenceChanged;
        Closed += (_, _) => { SystemEvents.UserPreferenceChanged -= PreferenceChanged; EndJob(); };
        var local = Path.Combine(Home, "Sunno Interviews.zip");
        if (File.Exists(local))
        {
            interviews = local;
            Suite.SelectedIndex = 1;
            Compare.IsChecked = true;
        }
        included.UnionWith(methods.Select(m => m.id));
        BindMotion();
        ready = true;
        UpdateView();
        Loaded += (_, _) => VerifyIfRequested();
    }

    private void PreferenceChanged(object sender, UserPreferenceChangedEventArgs e) => Dispatcher.BeginInvoke(() => Palette());

    private void Palette(bool? darkOverride = null)
    {
        bool dark = darkOverride ?? (Registry.GetValue(@"HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
                                                        "AppsUseLightTheme", 1) is 0);
        void Set(string name, string light, string night, Brush accessible) =>
            Resources[name] = SystemParameters.HighContrast ? accessible :
                new SolidColorBrush((Color)ColorConverter.ConvertFromString(dark ? night : light));
        Set("Surface", "#FFFFFF", "#202020", SystemColors.WindowBrush);
        Set("Side", "#F4F5F6", "#272727", SystemColors.WindowBrush);
        Set("Ink", "#191C1E", "#FAFAFA", SystemColors.WindowTextBrush);
        Set("MutedInk", "#545C62", "#BEBFC3", SystemColors.WindowTextBrush);
        Set("Line", "#E1E4E7", "#3B3B3B", SystemColors.WindowTextBrush);
        Set("Switch", "#E9ECEF", "#353535", SystemColors.ControlBrush);
        Set("Hover", "#DDE2E6", "#454545", SystemColors.ControlBrush);
        Set("Selected", "#DDEEF9", "#173A50", SystemColors.ControlBrush);
        Set("Brand", "#0067B8", "#64C6FA", SystemColors.HighlightBrush);
        Set("OnBrand", "#FFFFFF", "#102333", SystemColors.HighlightTextBrush);
    }

    private void ViewChanged(object sender, RoutedEventArgs e)
    {
        if (!ready) return;
        UpdateView();
        if (!SystemParameters.ClientAreaAnimation) return;
        FrameworkElement panel = IsCompare ? Comparing : Listening;
        var slide = new TranslateTransform();
        panel.RenderTransform = slide;
        slide.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(12, 0, TimeSpan.FromMilliseconds(265))
            { EasingFunction = new ExponentialEase { EasingMode = EasingMode.EaseOut, Exponent = 5 } });
        panel.BeginAnimation(OpacityProperty, new DoubleAnimation(.24, 1, TimeSpan.FromMilliseconds(200)));
    }

    private void UpdateView()
    {
        Comparing.Visibility = All.Visibility = Show(IsCompare);
        Listening.Visibility = Clear.Visibility = SourceBox.Visibility = Show(!IsCompare);
        Report.Visibility = Show(IsCompare && report != null);
        Status.Text = "Ready";
        DisplayChoices();
        Estimate(null, null);
        UpdateJob();
    }

    private void DisplayChoices()
    {
        Choices.Children.Clear();
        foreach (var m in methods)
        {
            ToggleButton item = IsCompare ? new CheckBox { IsChecked = included.Contains(m.id) }
                                          : new RadioButton { IsChecked = current == m, GroupName = "Method" };
            item.Content = m.name;
            item.FontSize = 13.5;
            item.ToolTip = m.detail;
            item.Cursor = Cursors.Hand;
            item.VerticalContentAlignment = VerticalAlignment.Center;
            item.Padding = new Thickness(6, 0, 0, 0);
            item.Background = Brushes.Transparent;
            var row = new Border { Child = item, CornerRadius = new CornerRadius(5), MinHeight = 32,
                                   Padding = new Thickness(10, 0, 4, 0), Margin = new Thickness(0, 1, 5, 1) };
            row.MouseEnter += (_, _) => {
                if (IsCompare || current != m) row.SetResourceReference(Border.BackgroundProperty, "Hover");
            };
            row.MouseLeave += (_, _) => {
                if (IsCompare || current != m) row.Background = Brushes.Transparent;
            };
            item.Click += (_, _) => {
                if (IsCompare)
                {
                    if (item.IsChecked == true) included.Add(m.id); else included.Remove(m.id);
                    Preset.SelectedIndex = 4;
                }
                else
                {
                    current = m;
                    Highlight();
                }
                Estimate(null, null);
            };
            if (!IsCompare)
                item.Checked += (_, _) => { current = m; Highlight(); Estimate(null, null); };
            Choices.Children.Add(row);
        }
        Highlight();
    }

    private void Highlight()
    {
        if (IsCompare) return;
        for (int i = 0; i < Choices.Children.Count; i++)
        {
            var row = (Border)Choices.Children[i];
            if (methods[i] == current) row.SetResourceReference(Border.BackgroundProperty, "Selected");
            else row.Background = Brushes.Transparent;
        }
    }

    private void SelectAll(object sender, RoutedEventArgs e)
    {
        if (included.Count == methods.Count)
        {
            included.Clear();
            Preset.SelectedIndex = 4;
            DisplayChoices();
            Estimate(null, null);
        }
        else Preset.SelectedIndex = 0;
    }

    private void PresetChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!ready || Preset.SelectedIndex == 4) return;
        included.Clear();
        foreach (var m in methods)
        {
            bool whisper = m.engine is "large" or "turbo" or "distil";
            if (Preset.SelectedIndex switch { 1 => whisper, 2 => !whisper || m.id == "control", 3 => m.id == "zip", _ => true })
                included.Add(m.id);
        }
        DisplayChoices();
        Estimate(null, null);
    }

    private void ChooseAudio(object sender, RoutedEventArgs e)
    {
        if (interviews != null) interviews = null;
        else
        {
            var pick = new OpenFileDialog { Title = "Choose a Sunno interview set", Filter = "Sunno interviews (*.zip)|*.zip" };
            if (pick.ShowDialog(this) != true) return;
            interviews = pick.FileName;
        }
        Estimate(null, null);
    }

    private void Estimate(object? sender, RoutedEventArgs? e)
    {
        if (!ready) return;
        MethodsTitle.Text = IsCompare ? $"Methods ({included.Count})" : "Method";
        All.Content = included.Count == methods.Count ? "Clear all" : "Select all";
        Detail.Text = IsCompare ? "Include Whisper large-v3 to compare against the baseline." : current.detail;
        Choose.Content = interviews == null ? "Use interviews…" : "Use built-in clips";
        Samples.Text = interviews == null ? "Built-in clips" : Path.GetFileName(interviews);
        Samples.ToolTip = Samples.Text;
        int runs = included.Count * (Repeat.IsChecked == true ? 2 : 1);
        double seconds = (interviews == null ? new[] { 44.4, 224.4, 843 } : new[] { 54.3, 206.6, 390.8 })[Suite.SelectedIndex];
        EstimateText.Text = runs == 0 ? "Choose one or more methods." :
            $"{runs} {(runs == 1 ? "run" : "runs")} · about {Math.Ceiling(seconds * runs / 60)} min of replay";
        bool cuda = included.Any(id => id != "zip");
        bool offline = Directory.Exists(Path.Combine(Home, "Offline"));
        Space.Text = !cuda ? "Zipformer runs on the CPU. Allow extra time for setup and final captions." :
            (offline ? "Models and GPU libraries are included. " : "The first run downloads models and GPU libraries. Keep 22 GB free for all methods. ") +
            (included.Contains("trt") ? "TensorRT can take several minutes to prepare on this GPU." : "Allow extra time for setup and final captions.");
        Action.IsEnabled = job != null || !IsCompare || runs != 0;
    }

    private void UpdateJob()
    {
        bool active = job != null;
        Choices.IsEnabled = Tabs.IsEnabled = Settings.IsEnabled = SourceBox.IsEnabled = All.IsEnabled = !active;
        Pause.Visibility = Show(active && !IsCompare);
        Pause.Content = paused ? "_Resume" : "_Pause";
        Action.IsEnabled = !stopping && (active || !IsCompare || included.Count != 0);
        Action.Content = active ? stopping ? "Stopping…" : "_Stop" : IsCompare ? "_Run comparison" : "_Start";
        EmptyTitle.Text = active ? paused ? "Paused" : "Waiting for speech" : "Live English captions";
        if (!active || paused || stopping) listening = false;
        UpdateVoice();
        Hint.Text = active ? paused ? "Resume when you’re ready." : "Captions will appear here." : "Choose your audio source and press Start.";
    }

    private void ClearCaptions(object sender, RoutedEventArgs e)
    {
        if (lines.Count != 0) cleared = Math.Max(cleared, lines.Keys.Max());
        lines.Clear();
        Captions.Children.Clear();
        Clear.IsEnabled = false;
        Empty.Visibility = Visibility.Visible;
        Jump(this, e);
    }

    private void Jump(object sender, RoutedEventArgs e)
    {
        following = true;
        Scroll.ScrollToEnd();
        Skip.Visibility = Visibility.Collapsed;
    }

    private void OnScroll(object sender, ScrollChangedEventArgs e)
    {
        if (e.OriginalSource != Scroll || !ready) return;
        if (e.ExtentHeightChange == 0 && e.ViewportHeightChange == 0 && e.VerticalChange != 0)
            following = Scroll.ScrollableHeight - Scroll.VerticalOffset <= 36;
        else if (following) Scroll.ScrollToEnd();
        if (Scroll.ScrollableHeight <= 0) following = true;
        Skip.Visibility = Show(!following);
    }

    private void Caption(string kind, int id, string text)
    {
        if (id <= cleared) return;
        if (kind == "discard" || string.IsNullOrWhiteSpace(text))
        {
            if (lines.Remove(id, out var removed)) Captions.Children.Remove(removed);
        }
        else
        {
            if (!lines.TryGetValue(id, out var line))
            {
                if (kind == "correction" && lines.Keys.Any(k => k > id)) return;
                line = new TextBlock { FontSize = 25, LineHeight = 35, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 14) };
                Captions.Children.Add(line);
                lines[id] = line;
            }
            line.Text = text;
            line.SetResourceReference(TextBlock.ForegroundProperty, kind == "partial" ? "MutedInk" : "Ink");
        }
        Empty.Visibility = Show(lines.Count == 0);
        Clear.IsEnabled = lines.Count > 0;
    }

    private void OpenReport(object sender, RoutedEventArgs e)
    {
        try
        {
            if (report != null && File.Exists(report))
                Process.Start(new ProcessStartInfo(report) { UseShellExecute = true });
            else Status.Text = "The saved report has moved. Run another comparison to create a report.";
        }
        catch (System.ComponentModel.Win32Exception ex) { Status.Text = ex.Message; }
    }

    private void PauseLive(object sender, RoutedEventArgs e)
    {
        paused = !paused;
        Send(paused ? "pause" : "resume");
        UpdateJob();
    }

    private void Send(string command)
    {
        try { if (job is { HasExited: false }) job.StandardInput.WriteLine(command); }
        catch (IOException) { Status.Text = "Speech engine disconnected."; }
    }

    private void EndJob()
    {
        try { if (job is { HasExited: false }) job.Kill(true); }
        catch (InvalidOperationException) { }
    }

    private async void Start(object sender, RoutedEventArgs e)
    {
        if (job != null)
        {
            stopping = true;
            UpdateJob();
            var old = job;
            if (IsCompare) Send("stop"); else job.StandardInput.Close();
            await Task.Delay(2500);
            if (job == old) EndJob();
            return;
        }
        var info = new ProcessStartInfo(Path.Combine(Engine, "python", "python.exe"))
        {
            WorkingDirectory = Engine, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true, RedirectStandardInput = true,
            StandardOutputEncoding = Encoding.UTF8, StandardInputEncoding = new UTF8Encoding(false)
        };
        info.Environment["Sunno_DATA_DIR"] = Profile;
        info.Environment["OPENBLAS_NUM_THREADS"] = "1";
        info.Environment["OMP_NUM_THREADS"] = "2";
        info.Environment["PYTHONUTF8"] = "1";
        if (Directory.Exists(Path.Combine(Home, "Offline")))
        {
            info.Environment["SUNNO_BETA_BUNDLE"] = Path.Combine(Home, "Offline");
            info.Environment["SUNNO_BETA_OFFLINE"] = "1";
        }
        void Args(params string[] values) { foreach (var value in values) info.ArgumentList.Add(value); }
        Args("-B", "-u", "-m");
        if (IsCompare)
        {
            report = null;
            Report.Visibility = Visibility.Collapsed;
            Args("Beta.run", "--interactive", "--methods", string.Join(",", methods.Where(m => included.Contains(m.id)).Select(m => m.id)), "--suite", suites[Suite.SelectedIndex]);
            if (interviews != null) Args("--interviews", interviews);
            if (Repeat.IsChecked == true) Args("--repeat");
        }
        else
        {
            ClearCaptions(this, e);
            cleared = -1;
            string source = new[] { "loopback", "microphone", "combined" }[SourceBox.SelectedIndex];
            Args("Beta.worker", current.id, "live:" + source, "", "", "");
        }
        Status.Text = "Preparing…";
        failed = paused = stopping = false;
        try
        {
            using var child = Process.Start(info) ?? throw new IOException("Cannot start the speech engine.");
            job = child;
            UpdateJob();
            child.BeginErrorReadLine();
            while (await child.StandardOutput.ReadLineAsync() is string line)
            {
                try { Receive(line); }
                catch (JsonException) { }
            }
            await child.WaitForExitAsync();
            if (stopping) Status.Text = "Stopped";
            else if (!failed && (!IsCompare || child.ExitCode != 0))
                Status.Text = $"The engine exited with code {child.ExitCode}. Try again or choose another method.";
        }
        catch (Exception ex)
        {
            EndJob();
            Status.Text = ex.Message;
        }
        finally
        {
            job = null;
            stopping = paused = false;
            UpdateJob();
        }
    }

    private void Receive(string line)
    {
        using var json = JsonDocument.Parse(line);
        var msg = json.RootElement;
        string Get(string key) => msg.TryGetProperty(key, out var p) && p.ValueKind == JsonValueKind.String ? p.GetString() ?? "" : "";
        var kind = Get("type");
        switch (kind)
        {
            case "partial": case "final": case "discard": case "correction":
                Caption(kind, msg.GetProperty("id").GetInt32(), Get("text"));
                break;
            case "saved":
                report = Get("path");
                Report.Visibility = Visibility.Visible;
                break;
            case "input":
                Status.Text = Get("message").Length > 0 ? Get("message") : paused ? "Paused" : Get("state");
                break;
            case "status":
                listening = Get("state") == "listening" && !paused && !stopping;
                UpdateVoice();
                if (listening) Status.Text = "Listening";
                else if (paused) Status.Text = "Paused";
                break;
            case "failure": case "done": case "error": case "progress":
                failed = kind is "failure" or "done";
                Status.Text = Get("message");
                break;
        }
        Status.ToolTip = Status.Text;
    }
}
