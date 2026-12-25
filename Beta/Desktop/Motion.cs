using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Animation;

namespace SunnoBeta;

public partial class MainWindow
{
    private static void Feedback(object sender, RoutedEventArgs e)
    {
        if (!SystemParameters.ClientAreaAnimation || e.OriginalSource is not ButtonBase button ||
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
        var point = button.IsMouseOver ? Mouse.GetPosition(button) : new Point(button.ActualWidth / 2, button.ActualHeight / 2);
        var ripple = new Ripple(button, point);
        layer.Add(ripple);
        var animation = new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(350));
        animation.Completed += (_, _) => layer.Remove(ripple);
        ripple.BeginAnimation(Ripple.ProgressProperty, animation);
    }

    private sealed class Ripple : Adorner
    {
        internal static readonly DependencyProperty ProgressProperty = DependencyProperty.Register(
            "Progress", typeof(double), typeof(Ripple), new FrameworkPropertyMetadata(0d, FrameworkPropertyMetadataOptions.AffectsRender));
        private readonly Point point;
        public Ripple(UIElement target, Point point) : base(target)
        {
            this.point = point;
            IsHitTestVisible = false;
        }
        protected override void OnRender(DrawingContext dc)
        {
            var t = (double)GetValue(ProgressProperty);
            var r = 28 * (.28 + .85 * (1 - Math.Pow(1 - t, 2)));
            var brush = ((Control)AdornedElement).Foreground;
            dc.PushClip(new RectangleGeometry(new Rect(AdornedElement.RenderSize), 6, 6));
            dc.PushOpacity(.16 * (1 - t));
            dc.DrawEllipse(brush, new Pen(brush, 2), point, r, r);
            dc.Pop();
            dc.Pop();
        }
    }
}
