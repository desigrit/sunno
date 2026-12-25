using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace SunnoBeta;

public partial class MainWindow
{
    // The release workflow runs the packaged app on a disposable Windows runner.
    private async void VerifyIfRequested()
    {
        var args = Environment.GetCommandLineArgs();
        if (args.Length != 3 || args[1] != "--verify" || Environment.GetEnvironmentVariable("GITHUB_ACTIONS") != "true") return;
        var folder = args[2];
        Directory.CreateDirectory(folder);
        try
        {
            async Task Capture(string name)
            {
                await Task.Delay(550);
                UpdateLayout();
                var client = (FrameworkElement)Content;
                var bitmap = new RenderTargetBitmap((int)client.ActualWidth, (int)client.ActualHeight, 96, 96, PixelFormats.Pbgra32);
                bitmap.Render(this);
                var png = new PngBitmapEncoder();
                png.Frames.Add(BitmapFrame.Create(bitmap));
                using var file = File.Create(Path.Combine(folder, name + ".png"));
                png.Save(file);
            }
            if (Choices.Children.Count != 17 || !Action.IsEnabled) throw new InvalidOperationException("Live choices unavailable.");
            await Capture("live");
            Feedback(Action);
            Receive("""{"type":"status","state":"listening"}""");
            if (Bands.Children.Count != 6) throw new InvalidOperationException("Missing listening indicator.");
            await Capture("listening");
            paused = true;
            UpdateVoice();
            if (Bands.Children.Count != 0 || Voice.IsVisible) throw new InvalidOperationException("Listening indicator still active.");
            paused = listening = false;
            for (int i = 1; i <= 28; i++) Caption("final", i, "Speech is easier to follow when captions keep up with the conversation.");
            await Dispatcher.Yield(DispatcherPriority.ApplicationIdle);
            Scroll.ScrollToVerticalOffset(35);
            await Task.Delay(250);
            Caption("partial", 29, "The next sentence");
            await Task.Delay(250);
            if (following || Scroll.VerticalOffset > 80) throw new InvalidOperationException("Scrolled past the reader.");
            Jump(this, new RoutedEventArgs());
            await Task.Delay(250);
            Caption("final", 29, "The next sentence has arrived.");
            await Task.Delay(250);
            if (!following || Math.Abs(Scroll.ScrollableHeight - Scroll.VerticalOffset) > 2) throw new InvalidOperationException("Following failed.");
            ClearCaptions(this, new RoutedEventArgs());
            ThemeMode = ThemeMode.Dark;
            Palette(true);
            Width = 830;
            Height = 640;
            Compare.IsChecked = true;
            await Capture("compare");
            Feedback(Choose, new Point(15, 18));
            SelectAll(this, new RoutedEventArgs());
            if (Action.IsEnabled) throw new InvalidOperationException("An empty selection can run.");
            Preset.SelectedIndex = 3;
            if (included.Count != 1 || !included.Contains("zip")) throw new InvalidOperationException("CPU selection failed.");
            Action.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            for (int i = 0; i < 1800 && job != null; i++) await Task.Delay(100);
            if (job != null || report == null || !File.Exists(report) || Status.Text != "Comparison complete")
                throw new InvalidOperationException(Status.Text);
            File.Copy(report, Path.Combine(folder, "Report.html"), true);
            Application.Current.Shutdown(0);
        }
        catch (Exception ex)
        {
            File.WriteAllText(Path.Combine(folder, "error.txt"), ex.ToString());
            Application.Current.Shutdown(1);
        }
    }
}
