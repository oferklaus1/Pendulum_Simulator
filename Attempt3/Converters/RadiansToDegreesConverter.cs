using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Attempt3.Converters
{
    public class RadiansToDegreesConverter : IValueConverter
    {
        public object? Convert(object? value, Type targetType, object? parameter, CultureInfo culture)
        {
            if (value is double radians)
            {
                return radians * (180.0 / Math.PI);
            }

            return value;
        }

        public object? ConvertBack(object? value, Type targetType, object? parameter, CultureInfo culture)
        {
            if (value is double degrees)
            {
                return degrees * (Math.PI / 180.0);
            }

            return value;
        }
    }
}