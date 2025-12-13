"""
Polyline decoding utilities (Google Encoded Polyline Algorithm).
"""

from typing import List, Tuple


def decode_polyline(polyline: str) -> List[Tuple[float, float]]:
    """
    Decode an encoded polyline into a list of (lat, lng).
    """
    if not polyline:
        return []

    coords: List[Tuple[float, float]] = []
    index = 0
    lat = 0
    lng = 0

    length = len(polyline)
    while index < length:
        shift = 0
        result = 0
        while True:
            b = ord(polyline[index]) - 63
            index += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        dlat = ~(result >> 1) if (result & 1) else (result >> 1)
        lat += dlat

        shift = 0
        result = 0
        while True:
            b = ord(polyline[index]) - 63
            index += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        dlng = ~(result >> 1) if (result & 1) else (result >> 1)
        lng += dlng

        coords.append((lat / 1e5, lng / 1e5))

    return coords


