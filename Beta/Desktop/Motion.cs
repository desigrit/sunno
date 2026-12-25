using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Shapes;

namespace SunnoBeta;

public partial class MainWindow
{
    // These two HQ Lottie files use only shape layers, scale and opacity.
    // Translate their keyframes to WPF animations so no animation runtime is needed.
    private static JsonElement MotionAsset(string name)
    {
        using var stream = typeof(MainWindow).Assembly.GetManifestResourceStream($"SunnoBeta.{name}.json")!;
        return JsonSerializer.Deserialize<JsonElement>(stream);
    }

    private static readonly JsonElement touch = MotionAsset("Touch");
    private static readonly JsonElement voice = MotionAsset("Voice");
    private bool listening;
    private ButtonBase? pressed;

    private static DoubleAnimationUsingKeyFrames Track(JsonElement doc, JsonElement property, int axis, bool loop)
    {
        var fps = doc.GetProperty("fr").GetDouble();
        var anim = new DoubleAnimationUsingKeyFrames {
            Duration = TimeSpan.FromSeconds(doc.GetProperty("op").GetDouble() / fps),
            RepeatBehavior = loop ? RepeatBehavior.Forever : new RepeatBehavior(1)
        };
        var keys = property.GetProperty("k");
        for (int i = 0; i < keys.GetArrayLength(); i++)
        {
            var key = keys[i];
            var ease = keys[Math.Max(0, i-1)];
            var start = ease.GetProperty("o");
            var end = ease.GetProperty("i");
            var curve = new KeySpline(start.GetProperty("x")[0].GetDouble(), start.GetProperty("y")[0].GetDouble(),
                                      end.GetProperty("x")[0].GetDouble(), end.GetProperty("y")[0].GetDouble());
            var time = TimeSpan.FromSeconds(key.GetProperty("t").GetDouble() / fps);
            anim.KeyFrames.Add(new SplineDoubleKeyFrame(key.GetProperty("s")[axis].GetDouble()/100, KeyTime.FromTimeSpan(time), curve));
        }
        return anim;
    }

    private static ButtonBase? HitButton(object source)
    {
        for (var node = source as Visual; node != null; node = VisualTreeHelper.GetParent(node) as Visual)
            if (node is ButtonBase button) return button;
        return null;
    }

    private void BindMotion()
    {
        PreviewMouseLeftButtonDown += (_, e) => {
            pressed = HitButton(e.OriginalSource);
            if (pressed != null) Feedback(pressed, e.GetPosition(pressed));
        };
        PreviewKeyDown += (_, e) => {
            if (e.IsRepeat) return;
            pressed = e.Key is Key.Enter or Key.Space ? HitButton(e.OriginalSource) : null;
            if (pressed != null) Feedback(pressed);
        };
        AddHandler(ButtonBase.ClickEvent, new RoutedEventHandler((_, e) => {
            if (e.OriginalSource is ButtonBase button && button != pressed) Feedback(button);
            pressed = null;
        }), true);
        StateChanged += (_, _) => UpdateVoice();
        IsVisibleChanged += (_, _) => UpdateVoice();
        Closed += (_, _) => { listening = false; UpdateVoice(); };
    }

    private void UpdateVoice()
    {
        var active = listening && !IsCompare && !paused && !stopping && IsVisible && WindowState != WindowState.Minimized;
        Voice.Visibility = Show(active);
        foreach (FrameworkElement item in Bands.Children)
            item.RenderTransform.BeginAnimation(ScaleTransform.ScaleYProperty, null);
        Bands.Children.Clear();
        if (!active) return;
        foreach (var layer in voice.GetProperty("layers").EnumerateArray())
        {
            var shape = layer.GetProperty("shapes")[0];
            var size = shape.GetProperty("s").GetProperty("k");
            var props = layer.GetProperty("ks");
            var pos = props.GetProperty("p").GetProperty("k");
            var scale = new ScaleTransform(1, props.GetProperty("s").GetProperty("k")[0].GetProperty("s")[1].GetDouble()/100);
            var band = new Rectangle { Width = size[0].GetDouble(), Height = size[1].GetDouble(),
                RadiusX = 1.75, RadiusY = 1.75, RenderTransformOrigin = new Point(.5, .5), RenderTransform = scale };
            band.SetResourceReference(Shape.FillProperty, "Brand");
            Canvas.SetLeft(band, pos[0].GetDouble() - band.Width/2);
            Canvas.SetTop(band, pos[1].GetDouble() - band.Height/2);
            Bands.Children.Add(band);
            if (SystemParameters.ClientAreaAnimation)
                scale.BeginAnimation(ScaleTransform.ScaleYProperty, Track(voice, props.GetProperty("s"), 1, true));
        }
    }

    private static void Feedback(ButtonBase button, Point? contact = null)
    {
        if (!SystemParameters.ClientAreaAnimation || !button.IsEnabled ||
            VisualTreeHelper.GetChildrenCount(button) == 0 ||
            VisualTreeHelper.GetChild(button, 0) is not FrameworkElement plate) return;
        var scale = new ScaleTransform();
        plate.RenderTransformOrigin = new Point(.5, .5);
        plate.RenderTransform = scale;
        double depth = Math.Min(.065, 12 / Math.Max(1, Math.Max(plate.ActualWidth, plate.ActualHeight)));
        var bounce = new DoubleAnimationUsingKeyFrames { Duration = TimeSpan.FromMilliseconds(330) };
        foreach (var (time, factor) in new[] { (0d, 0d), (.19, -1), (.54, .39), (.79, -.09), (1, 0) })
            bounce.KeyFrames.Add(new SplineDoubleKeyFrame(1 + factor * depth, KeyTime.FromPercent(time), new KeySpline(.27, 0, .35, 1)));
        scale.BeginAnimation(ScaleTransform.ScaleXProperty, bounce);
        scale.BeginAnimation(ScaleTransform.ScaleYProperty, bounce);
        var layer = AdornerLayer.GetAdornerLayer(button);
        if (layer == null) return;
        var point = contact ?? new Point(button.ActualWidth / 2, button.ActualHeight / 2);
        var ripple = new Ripple(button, point);
        layer.Add(ripple);
        var life = new DoubleAnimation(1, 1, TimeSpan.FromSeconds(touch.GetProperty("op").GetDouble()/touch.GetProperty("fr").GetDouble()));
        life.Completed += (_, _) => layer.Remove(ripple);
        ripple.BeginAnimation(OpacityProperty, life);
    }

    private sealed class Ripple : Adorner
    {
        private readonly Canvas drawing = new();
        public Ripple(ButtonBase target, Point point) : base(target)
        {
            IsHitTestVisible = false;
            AddVisualChild(drawing);
            drawing.Clip = new RectangleGeometry(new Rect(target.RenderSize), 6, 6);
            foreach (var layer in touch.GetProperty("layers").EnumerateArray().Reverse())
            {
                var props = layer.GetProperty("ks");
                var shapes = layer.GetProperty("shapes");
                var dim = shapes[0].GetProperty("s").GetProperty("k");
                var scale = new ScaleTransform();
                var spot = new Ellipse { Width = dim[0].GetDouble(), Height = dim[1].GetDouble(),
                                         RenderTransformOrigin = new Point(.5,.5), RenderTransform = scale };
                if (shapes[1].GetProperty("ty").GetString() == "st")
                {
                    spot.Stroke = target.Foreground;
                    spot.StrokeThickness = shapes[1].GetProperty("w").GetProperty("k").GetDouble();
                }
                else spot.Fill = target.Foreground;
                Canvas.SetLeft(spot, point.X-spot.Width/2);
                Canvas.SetTop(spot, point.Y-spot.Height/2);
                drawing.Children.Add(spot);
                spot.BeginAnimation(OpacityProperty, Track(touch, props.GetProperty("o"), 0, false));
                scale.BeginAnimation(ScaleTransform.ScaleXProperty, Track(touch, props.GetProperty("s"), 0, false));
                scale.BeginAnimation(ScaleTransform.ScaleYProperty, Track(touch, props.GetProperty("s"), 1, false));
            }
        }
        protected override int VisualChildrenCount => 1;
        protected override Visual GetVisualChild(int index) => drawing;
        protected override Size MeasureOverride(Size available) { drawing.Measure(available); return AdornedElement.RenderSize; }
        protected override Size ArrangeOverride(Size final) { drawing.Arrange(new Rect(final)); return final; }
    }
}
