"""
PRODUCTION Embroidery Digitizer v12.0
- Professional embroidery density values
- Single endpoint returning BOTH DST file + Preview image

PROFESSIONAL SETTINGS:
- Fill density: 0.4mm (industry standard)
- Underlay density: 2mm
- Outline stitch length: 1.5mm
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile
import shutil
import base64
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw
import math
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from io import BytesIO

# Embroidery library
from pyembroidery import (
    EmbPattern, 
    STITCH, JUMP, TRIM, COLOR_CHANGE, END,
    write_dst, write_pes, write_exp, write_jef
)

try:
    from sklearn.cluster import KMeans
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


app = FastAPI(
    title="Production Embroidery Digitizer",
    description="Professional embroidery digitizing with correct density values",
    version="12.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# CONFIGURATION - PROFESSIONAL EMBROIDERY VALUES
# ============================================================================

@dataclass 
class ProfessionalConfig:
    """
    Professional embroidery settings based on industry standards.
    
    All measurements in millimeters, converted internally.
    
    DENSITY EXPLANATION:
    - Fill density 0.4mm = rows are 0.4mm apart = very dense, no gaps
    - Underlay 2mm = foundation stitches 2mm apart
    - Outline 1.5mm = running stitch length 1.5mm
    """
    
    # Target output width in mm (design will be scaled to this)
    TARGET_WIDTH_MM: float = 100.0
    
    # FILL DENSITY - 0.4mm between rows (industry standard for dense fill)
    # This is the key setting for "no gaps"
    FILL_DENSITY_MM: float = 0.4
    
    # Fill stitch length (how long each stitch is)
    FILL_STITCH_LENGTH_MM: float = 3.0
    
    # UNDERLAY DENSITY - 2mm between underlay rows
    UNDERLAY_DENSITY_MM: float = 2.0
    UNDERLAY_STITCH_LENGTH_MM: float = 4.0
    
    # OUTLINE - 1.5mm stitch length
    OUTLINE_STITCH_LENGTH_MM: float = 1.5
    
    # Satin border width
    SATIN_WIDTH_MM: float = 2.0
    SATIN_DENSITY_MM: float = 0.3  # Very dense satin
    
    # Maximum stitch length (DST format limit is 12.1mm)
    MAX_STITCH_MM: float = 12.0
    
    # pyembroidery uses 0.1mm units (10 units = 1mm)
    UNITS_PER_MM: int = 10


# ============================================================================
# PREVIEW GENERATOR
# ============================================================================

class PreviewGenerator:
    """Generate preview images from embroidery patterns."""
    
    @staticmethod
    def generate_preview(pattern: EmbPattern, 
                        width: int = 600,
                        height: int = 600,
                        background_color: Tuple[int, int, int] = (255, 255, 255),
                        line_width: int = 1) -> Image.Image:
        """Generate preview image from embroidery pattern."""
        
        bounds = pattern.bounds()
        if bounds is None or all(b == 0 for b in bounds):
            return Image.new('RGB', (width, height), background_color)
        
        min_x, min_y, max_x, max_y = bounds
        
        margin = 40
        pattern_width = max_x - min_x
        pattern_height = max_y - min_y
        
        if pattern_width == 0 or pattern_height == 0:
            return Image.new('RGB', (width, height), background_color)
        
        scale_x = (width - 2 * margin) / pattern_width
        scale_y = (height - 2 * margin) / pattern_height
        scale = min(scale_x, scale_y)
        
        offset_x = margin + (width - 2 * margin - pattern_width * scale) / 2 - min_x * scale
        offset_y = margin + (height - 2 * margin - pattern_height * scale) / 2 - min_y * scale
        
        img = Image.new('RGB', (width, height), background_color)
        draw = ImageDraw.Draw(img)
        
        # Default colors
        default_colors = [
            '#000000', '#FF0000', '#00AA00', '#0000FF', 
            '#FFAA00', '#AA00AA', '#00AAAA', '#FF0080'
        ]
        
        # Get thread colors from pattern
        thread_colors = []
        for thread in pattern.threadlist:
            hex_val = None
            # Try different ways to get the color
            if hasattr(thread, 'hex') and thread.hex:
                hex_val = thread.hex
            elif hasattr(thread, 'color') and thread.color:
                # Could be int or string
                if isinstance(thread.color, int):
                    hex_val = '{:06X}'.format(thread.color & 0xFFFFFF)
                elif isinstance(thread.color, str):
                    hex_val = thread.color
            
            if hex_val:
                # Clean up hex value
                hex_val = hex_val.replace('#', '').upper()
                # Ensure it's 6 characters
                if len(hex_val) == 6:
                    thread_colors.append('#' + hex_val)
                else:
                    thread_colors.append('#000000')
            else:
                thread_colors.append('#000000')
        
        # If no colors found, use defaults
        if not thread_colors or all(c == '#000000' for c in thread_colors):
            thread_colors = default_colors
        
        print(f"    Thread colors for preview: {thread_colors}")
        
        # Draw stitches
        current_color_idx = 0
        prev_x, prev_y = None, None
        
        for stitch in pattern.stitches:
            x = stitch[0] * scale + offset_x
            y = stitch[1] * scale + offset_y
            cmd = stitch[2]
            
            if cmd == STITCH:
                if prev_x is not None:
                    color = thread_colors[current_color_idx % len(thread_colors)]
                    draw.line([(prev_x, prev_y), (x, y)], fill=color, width=line_width)
                prev_x, prev_y = x, y
            
            elif cmd == JUMP:
                prev_x, prev_y = x, y
            
            elif cmd == TRIM:
                prev_x, prev_y = None, None
            
            elif cmd == COLOR_CHANGE:
                current_color_idx += 1
                prev_x, prev_y = None, None
        
        return img
    
    @staticmethod
    def image_to_base64(img: Image.Image, format: str = 'PNG') -> str:
        """Convert PIL Image to base64 string."""
        buffer = BytesIO()
        img.save(buffer, format=format)
        buffer.seek(0)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')


# ============================================================================
# IMAGE PROCESSOR
# ============================================================================

class ImageProcessor:
    """Process input images for digitizing."""
    
    @staticmethod
    def load_image(image_path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, int]]:
        """
        Load image and return BGR array, alpha channel (if any), and original size.
        """
        pil_image = Image.open(image_path)
        original_size = pil_image.size  # (width, height)
        
        has_alpha = pil_image.mode in ('RGBA', 'LA', 'PA')
        
        if has_alpha:
            pil_image = pil_image.convert('RGBA')
            np_image = np.array(pil_image)
            rgb = np_image[:, :, :3]
            alpha = np_image[:, :, 3]
        else:
            pil_image = pil_image.convert('RGB')
            rgb = np.array(pil_image)
            alpha = None
        
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, alpha, original_size
    
    @staticmethod
    def extract_foreground(image: np.ndarray, 
                          alpha: Optional[np.ndarray] = None,
                          bg_threshold: int = 240) -> np.ndarray:
        """Extract foreground mask from image."""
        h, w = image.shape[:2]
        
        # Use alpha channel if available
        if alpha is not None:
            mask = (alpha > 127).astype(np.uint8) * 255
            if np.count_nonzero(mask) > 100:
                return mask
        
        # Brightness threshold
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        for thresh in [bg_threshold, 230, 220, 200]:
            _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
            fg_ratio = np.count_nonzero(mask) / (h * w)
            if 0.02 < fg_ratio < 0.98:
                break
        
        # Clean up
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask
    
    @staticmethod
    def extract_colors(image: np.ndarray, 
                      fg_mask: np.ndarray,
                      n_colors: int = 6,
                      min_area: int = 50) -> List[Dict]:
        """Extract color regions using K-means."""
        
        fg_pixels = image[fg_mask > 127]
        if len(fg_pixels) < min_area:
            return []
        
        fg_rgb = cv2.cvtColor(fg_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2RGB).reshape(-1, 3)
        
        if not HAS_SKLEARN or len(fg_rgb) < n_colors:
            # Fallback: single color
            mean_color = np.mean(fg_rgb, axis=0).astype(np.uint8)
            hex_color = '#{:02X}{:02X}{:02X}'.format(mean_color[0], mean_color[1], mean_color[2])
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            return [{
                'mask': fg_mask,
                'contours': [c for c in contours if cv2.contourArea(c) > 30],
                'color': hex_color,
                'area': np.count_nonzero(fg_mask)
            }]
        
        # K-means clustering
        n_actual = min(n_colors, len(np.unique(fg_rgb, axis=0)))
        n_actual = max(1, n_actual)
        
        kmeans = KMeans(n_clusters=n_actual, random_state=42, n_init=10)
        labels = kmeans.fit_predict(fg_rgb)
        centers = kmeans.cluster_centers_.astype(np.uint8)
        
        # Create label image
        label_image = np.full(image.shape[:2], -1, dtype=np.int32)
        fg_indices = np.where(fg_mask > 127)
        for idx, (y, x) in enumerate(zip(fg_indices[0], fg_indices[1])):
            label_image[y, x] = labels[idx]
        
        regions = []
        for i, center in enumerate(centers):
            color_mask = (label_image == i).astype(np.uint8) * 255
            
            if np.count_nonzero(color_mask) < min_area:
                continue
            
            kernel = np.ones((3, 3), np.uint8)
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in contours if cv2.contourArea(c) > 30]
            
            if contours:
                hex_color = '#{:02X}{:02X}{:02X}'.format(center[0], center[1], center[2])
                regions.append({
                    'mask': color_mask,
                    'contours': contours,
                    'color': hex_color,
                    'area': np.count_nonzero(color_mask)
                })
        
        regions.sort(key=lambda r: r['area'], reverse=True)
        return regions
    
    @staticmethod
    def get_dominant_color(image: np.ndarray, mask: np.ndarray) -> str:
        """Get dominant color as hex string."""
        fg_pixels = image[mask > 127]
        if len(fg_pixels) == 0:
            return '#000000'
        rgb = cv2.cvtColor(fg_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2RGB).reshape(-1, 3)
        mean = np.mean(rgb, axis=0).astype(int)
        return '#{:02X}{:02X}{:02X}'.format(mean[0], mean[1], mean[2])


# ============================================================================
# PROFESSIONAL STITCH GENERATOR
# ============================================================================

class ProfessionalStitchGenerator:
    """
    Generate stitches with professional embroidery density values.
    
    Uses mm-based calculations for accuracy.
    """
    
    def __init__(self, config: ProfessionalConfig):
        self.config = config
        self.scale_factor = 1.0  # Will be set based on image size
    
    def set_scale(self, image_width_px: int, target_width_mm: float):
        """
        Calculate scale factor to convert pixels to embroidery units.
        
        pyembroidery uses 0.1mm units (10 units = 1mm)
        """
        # pixels to mm
        self.px_to_mm = target_width_mm / image_width_px
        # mm to embroidery units (0.1mm)
        self.mm_to_units = self.config.UNITS_PER_MM
        # Combined: pixels to units
        self.scale_factor = self.px_to_mm * self.mm_to_units
    
    def mm_to_px(self, mm: float) -> float:
        """Convert mm to pixels."""
        return mm / self.px_to_mm if self.px_to_mm > 0 else mm
    
    def generate_fill(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """
        Generate fill stitches with 0.4mm density.
        
        0.4mm density means rows are 0.4mm apart - very dense, no gaps.
        """
        height, width = mask.shape
        
        # Convert 0.4mm to pixels
        row_spacing_px = max(1, int(self.mm_to_px(self.config.FILL_DENSITY_MM)))
        stitch_length_px = max(2, int(self.mm_to_px(self.config.FILL_STITCH_LENGTH_MM)))
        
        stitches = []
        direction = 1
        stagger = 0
        
        for y in range(0, height, row_spacing_px):
            row_stitches = []
            segments = self._get_row_segments(mask, y)
            
            for start_x, end_x in segments:
                if end_x - start_x < 1:
                    continue
                
                offset = stagger % stitch_length_px
                x = start_x + offset
                
                if offset > 0:
                    row_stitches.append(self._to_units(start_x, y))
                
                while x < end_x:
                    row_stitches.append(self._to_units(x, y))
                    x += stitch_length_px
                
                if row_stitches and end_x > start_x:
                    last_x_px = row_stitches[-1][0] / self.scale_factor
                    if last_x_px < end_x - 1:
                        row_stitches.append(self._to_units(end_x - 1, y))
            
            if direction == -1:
                row_stitches.reverse()
            direction *= -1
            stagger += stitch_length_px // 4
            
            stitches.extend(row_stitches)
        
        return stitches
    
    def generate_underlay(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """
        Generate underlay with 2mm density.
        
        Perpendicular to fill direction for stability.
        """
        height, width = mask.shape
        
        # Convert 2mm to pixels
        col_spacing_px = max(1, int(self.mm_to_px(self.config.UNDERLAY_DENSITY_MM)))
        stitch_length_px = max(2, int(self.mm_to_px(self.config.UNDERLAY_STITCH_LENGTH_MM)))
        
        stitches = []
        direction = 1
        
        for x in range(0, width, col_spacing_px):
            col_stitches = []
            in_seg = False
            start_y = 0
            
            for y in range(height):
                pixel = mask[y, x] if x < width else 0
                
                if pixel > 127 and not in_seg:
                    in_seg = True
                    start_y = y
                elif (pixel <= 127 or y == height - 1) and in_seg:
                    in_seg = False
                    end_y = y if pixel <= 127 else y + 1
                    
                    for sy in range(start_y, end_y, stitch_length_px):
                        col_stitches.append(self._to_units(x, sy))
                    
                    if col_stitches and end_y > start_y:
                        last_y_px = col_stitches[-1][1] / self.scale_factor
                        if last_y_px < end_y - 1:
                            col_stitches.append(self._to_units(x, end_y - 1))
            
            if direction == -1:
                col_stitches.reverse()
            direction *= -1
            
            stitches.extend(col_stitches)
        
        return stitches
    
    def generate_outline(self, contour: np.ndarray) -> List[Tuple[int, int]]:
        """
        Generate outline with 1.5mm stitch length.
        """
        stitch_length_px = max(1, int(self.mm_to_px(self.config.OUTLINE_STITCH_LENGTH_MM)))
        
        points = contour.reshape(-1, 2)
        if len(points) < 2:
            return []
        
        stitches = [self._to_units(points[0][0], points[0][1])]
        accumulated = 0
        
        for i in range(1, len(points)):
            p1, p2 = points[i-1], points[i]
            dist = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
            accumulated += dist
            
            if accumulated >= stitch_length_px:
                stitches.append(self._to_units(p2[0], p2[1]))
                accumulated = 0
        
        # Close the loop
        if len(stitches) > 1:
            stitches.append(stitches[0])
        
        return stitches
    
    def generate_satin_border(self, contour: np.ndarray) -> List[Tuple[int, int]]:
        """Generate satin border around contour."""
        width_px = max(1, self.mm_to_px(self.config.SATIN_WIDTH_MM))
        density_px = max(0.5, self.mm_to_px(self.config.SATIN_DENSITY_MM))
        half_w = width_px / 2
        
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            return []
        
        # Resample for consistent density
        resampled = []
        for i in range(len(points)):
            resampled.append(tuple(points[i]))
            if i < len(points) - 1:
                p1, p2 = points[i], points[i+1]
                dist = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
                n_pts = max(1, int(dist / density_px))
                for j in range(1, n_pts):
                    t = j / n_pts
                    x = p1[0] + (p2[0] - p1[0]) * t
                    y = p1[1] + (p2[1] - p1[1]) * t
                    resampled.append((x, y))
        
        stitches = []
        for i in range(len(resampled) - 1):
            p1 = resampled[i]
            p2 = resampled[i + 1]
            
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            length = math.sqrt(dx*dx + dy*dy)
            
            if length < 0.3:
                continue
            
            nx = -dy / length
            ny = dx / length
            
            x1 = p1[0] + nx * half_w
            y1 = p1[1] + ny * half_w
            x2 = p1[0] - nx * half_w
            y2 = p1[1] - ny * half_w
            
            stitches.append(self._to_units(x1, y1))
            stitches.append(self._to_units(x2, y2))
        
        return stitches
    
    def _to_units(self, x_px: float, y_px: float) -> Tuple[int, int]:
        """Convert pixel coordinates to embroidery units."""
        return (int(x_px * self.scale_factor), int(y_px * self.scale_factor))
    
    def _get_row_segments(self, mask: np.ndarray, y: int) -> List[Tuple[int, int]]:
        """Find filled segments in a row."""
        segments = []
        height, width = mask.shape
        
        if y >= height:
            return segments
        
        row = mask[y, :]
        in_seg = False
        start = 0
        
        for x in range(width):
            if row[x] > 127 and not in_seg:
                in_seg = True
                start = x
            elif row[x] <= 127 and in_seg:
                in_seg = False
                segments.append((start, x))
        
        if in_seg:
            segments.append((start, width))
        
        return segments


# ============================================================================
# PATTERN BUILDER
# ============================================================================

class PatternBuilder:
    """Build embroidery pattern from stitches."""
    
    def __init__(self, config: ProfessionalConfig):
        self.config = config
        self.pattern = EmbPattern()
        self.total_stitches = 0
        self.color_count = 0
    
    def add_color_section(self, stitches: List[Tuple[int, int]], 
                          color_hex: str = "#000000",
                          is_first: bool = False):
        """Add stitches with a thread color."""
        if not stitches:
            return
        
        hex_clean = color_hex.replace('#', '')
        self.pattern.add_thread({'hex': hex_clean})
        
        if not is_first and self.color_count > 0:
            self.pattern.add_command(COLOR_CHANGE)
        
        self.color_count += 1
        
        # Remove duplicates
        cleaned = [stitches[0]]
        for st in stitches[1:]:
            if st != cleaned[-1]:
                cleaned.append(st)
        
        if len(cleaned) < 2:
            return
        
        self.pattern.add_stitch_absolute(JUMP, cleaned[0][0], cleaned[0][1])
        
        prev_x, prev_y = cleaned[0]
        max_dist = self.config.MAX_STITCH_MM * self.config.UNITS_PER_MM
        
        for x, y in cleaned[1:]:
            dist = math.sqrt((x-prev_x)**2 + (y-prev_y)**2)
            
            if dist > max_dist:
                n_splits = int(dist / max_dist) + 1
                for s in range(1, n_splits + 1):
                    t = s / n_splits
                    ix = int(prev_x + (x - prev_x) * t)
                    iy = int(prev_y + (y - prev_y) * t)
                    self.pattern.add_stitch_absolute(STITCH, ix, iy)
                    self.total_stitches += 1
            else:
                self.pattern.add_stitch_absolute(STITCH, x, y)
                self.total_stitches += 1
            
            prev_x, prev_y = x, y
        
        self.pattern.add_command(TRIM)
    
    def finalize(self):
        self.pattern.add_command(END)
    
    def write(self, output_path: str, format: str = 'dst'):
        format = format.lower()
        if format == 'dst':
            write_dst(self.pattern, output_path, {'max_stitch': 121})
        elif format == 'pes':
            write_pes(self.pattern, output_path)
        elif format == 'exp':
            write_exp(self.pattern, output_path)
        elif format == 'jef':
            write_jef(self.pattern, output_path)
        else:
            write_dst(self.pattern, output_path)
    
    def get_pattern(self) -> EmbPattern:
        return self.pattern
    
    def get_stats(self) -> Dict:
        return {
            'total_stitches': self.total_stitches,
            'color_count': self.color_count,
            'estimated_time_minutes': round(self.total_stitches / 600, 2)
        }


# ============================================================================
# MAIN DIGITIZER
# ============================================================================

class ProductionDigitizer:
    """
    Production-ready digitizer with professional settings.
    """
    
    def __init__(self, config: ProfessionalConfig = None):
        self.config = config or ProfessionalConfig()
        self.generator = ProfessionalStitchGenerator(self.config)
        self.processor = ImageProcessor()
        self.preview_gen = PreviewGenerator()
    
    def digitize(self, input_path: str, output_path: str,
                 format: str = 'dst',
                 target_width_mm: float = 100.0,
                 n_colors: int = 6,
                 single_color: bool = False,
                 include_underlay: bool = True,
                 include_fill: bool = True,
                 include_border: bool = True,
                 preview_size: int = 600) -> Dict:
        """
        Digitize image with professional settings.
        
        Returns dict with:
        - stats: stitch statistics
        - pattern: EmbPattern object
        - preview_base64: base64 encoded preview image
        """
        print("=" * 60)
        print("PRODUCTION DIGITIZER v12.0")
        print(f"Fill density: {self.config.FILL_DENSITY_MM}mm")
        print(f"Underlay density: {self.config.UNDERLAY_DENSITY_MM}mm")
        print(f"Outline stitch: {self.config.OUTLINE_STITCH_LENGTH_MM}mm")
        print("=" * 60)
        
        # Load image
        print("\n[1] Loading image...")
        image, alpha, (orig_w, orig_h) = self.processor.load_image(input_path)
        h, w = image.shape[:2]
        print(f"    Size: {w}x{h} pixels")
        print(f"    Target: {target_width_mm}mm width")
        
        # Set scale
        self.generator.set_scale(w, target_width_mm)
        print(f"    Scale: 1px = {self.generator.px_to_mm:.3f}mm")
        
        # Extract foreground
        print("\n[2] Extracting foreground...")
        fg_mask = self.processor.extract_foreground(image, alpha)
        fg_pixels = np.count_nonzero(fg_mask)
        print(f"    Foreground: {fg_pixels} pixels ({fg_pixels*100/(h*w):.1f}%)")
        
        if fg_pixels < 50:
            raise ValueError("No foreground detected")
        
        # Process
        if single_color:
            result = self._process_single_color(image, fg_mask, include_underlay, 
                                               include_fill, include_border)
        else:
            result = self._process_multi_color(image, fg_mask, n_colors,
                                              include_underlay, include_fill, include_border)
        
        # Write file
        print("\n[5] Writing file...")
        result['builder'].write(output_path, format)
        
        stats = result['builder'].get_stats()
        stats['file_size_kb'] = round(os.path.getsize(output_path) / 1024, 2)
        stats['colors_detected'] = result.get('colors', [])
        stats['output_path'] = output_path
        stats['settings'] = {
            'fill_density_mm': self.config.FILL_DENSITY_MM,
            'underlay_density_mm': self.config.UNDERLAY_DENSITY_MM,
            'outline_stitch_mm': self.config.OUTLINE_STITCH_LENGTH_MM,
            'target_width_mm': target_width_mm
        }
        
        # Generate preview
        print("\n[6] Generating preview...")
        pattern = result['builder'].get_pattern()
        preview_img = self.preview_gen.generate_preview(pattern, preview_size, preview_size)
        preview_base64 = self.preview_gen.image_to_base64(preview_img)
        
        print(f"\n✓ Complete: {stats['total_stitches']} stitches, {stats['color_count']} colors")
        
        return {
            'stats': stats,
            'pattern': pattern,
            'preview_base64': preview_base64
        }
    
    def _process_single_color(self, image, fg_mask, include_underlay, 
                              include_fill, include_border) -> Dict:
        """Process as single color."""
        print("\n[3] Single color mode...")
        
        color = self.processor.get_dominant_color(image, fg_mask)
        print(f"    Color: {color}")
        
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > 30]
        
        print("\n[4] Generating stitches...")
        all_stitches = []
        
        if include_underlay:
            underlay = self.generator.generate_underlay(fg_mask)
            all_stitches.extend(underlay)
            print(f"    Underlay: {len(underlay)}")
        
        if include_fill:
            fill = self.generator.generate_fill(fg_mask)
            all_stitches.extend(fill)
            print(f"    Fill: {len(fill)}")
        
        if include_border:
            for contour in contours:
                if len(contour) > 5:
                    border = self.generator.generate_satin_border(contour)
                    all_stitches.extend(border)
            print("    Border added")
        
        print(f"    Total: {len(all_stitches)}")
        
        builder = PatternBuilder(self.config)
        builder.add_color_section(all_stitches, color, is_first=True)
        builder.finalize()
        
        return {'builder': builder, 'colors': [color]}
    
    def _process_multi_color(self, image, fg_mask, n_colors, include_underlay,
                             include_fill, include_border) -> Dict:
        """Process as multi-color."""
        print(f"\n[3] Extracting up to {n_colors} colors...")
        
        regions = self.processor.extract_colors(image, fg_mask, n_colors)
        print(f"    Found {len(regions)} colors")
        
        if not regions:
            return self._process_single_color(image, fg_mask, include_underlay,
                                             include_fill, include_border)
        
        for r in regions:
            print(f"    - {r['color']}: {r['area']} px")
        
        print("\n[4] Generating stitches...")
        builder = PatternBuilder(self.config)
        colors = []
        
        for i, region in enumerate(regions):
            print(f"\n    Color {i+1}: {region['color']}...")
            
            all_stitches = []
            
            if include_underlay:
                underlay = self.generator.generate_underlay(region['mask'])
                all_stitches.extend(underlay)
            
            if include_fill:
                fill = self.generator.generate_fill(region['mask'])
                all_stitches.extend(fill)
            
            if include_border:
                for contour in region['contours']:
                    if len(contour) > 5:
                        border = self.generator.generate_satin_border(contour)
                        all_stitches.extend(border)
            
            print(f"      Stitches: {len(all_stitches)}")
            builder.add_color_section(all_stitches, region['color'], is_first=(i == 0))
            colors.append(region['color'])
        
        builder.finalize()
        return {'builder': builder, 'colors': colors}


# ============================================================================
# SINGLE API ENDPOINT - Returns BOTH DST and Preview
# ============================================================================

@app.get("/")
async def root():
    return {
        "service": "Production Embroidery Digitizer",
        "version": "12.0.0",
        "settings": {
            "fill_density": "0.4mm (industry standard)",
            "underlay_density": "2mm",
            "outline_stitch": "1.5mm"
        },
        "endpoint": "POST /digitize - Returns JSON with DST file + Preview image"
    }


@app.post("/digitize")
async def digitize(
    file: UploadFile = File(...),
    format: str = Form("dst"),
    target_width_mm: float = Form(100.0, description="Output width in mm"),
    n_colors: int = Form(6, description="Max colors (1-10)"),
    single_color: bool = Form(False, description="Force single color"),
    include_underlay: bool = Form(True),
    include_fill: bool = Form(True),
    include_border: bool = Form(True),
    preview_size: int = Form(600, description="Preview image size in pixels")
):
    """
    SINGLE ENDPOINT - Returns:
    1. DST/PES file as DIRECT DOWNLOAD
    2. Preview PNG as base64 in 'X-Preview-Image' header
    
    Professional settings:
    - Fill density: 0.4mm (very dense, no gaps)
    - Underlay: 2mm
    - Outline: 1.5mm
    
    Response:
    - Body: DST file (direct download)
    - Header 'X-Preview-Image': data:image/png;base64,... (for UI display)
    - Header 'X-Stitches': total stitch count
    - Header 'X-Colors': number of colors
    - Header 'X-Colors-List': comma-separated hex colors
    """
    if format not in ['dst', 'pes', 'exp', 'jef']:
        raise HTTPException(400, "Invalid format. Use: dst, pes, exp, jef")
    
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Save upload
        input_path = os.path.join(temp_dir, file.filename)
        with open(input_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        # Configure with professional values
        config = ProfessionalConfig()
        config.TARGET_WIDTH_MM = target_width_mm
        
        digitizer = ProductionDigitizer(config)
        
        # Output
        base_name = os.path.splitext(file.filename)[0]
        output_name = f"{base_name}.{format}"
        output_path = os.path.join(temp_dir, output_name)
        
        # Digitize
        result = digitizer.digitize(
            input_path, output_path, format, target_width_mm,
            n_colors, single_color, include_underlay, include_fill, 
            include_border, preview_size
        )
        
        stats = result['stats']
        
        # Copy to persistent location for download
        final_path = os.path.join(tempfile.gettempdir(), output_name)
        shutil.copy(output_path, final_path)
        
        # Return DST file as download with preview in headers
        return FileResponse(
            path=final_path,
            media_type='application/octet-stream',
            filename=output_name,
            headers={
                "X-Preview-Image": f"data:image/png;base64,{result['preview_base64']}",
                "X-Stitches": str(stats['total_stitches']),
                "X-Colors": str(stats['color_count']),
                "X-Colors-List": ','.join(stats.get('colors_detected', [])),
                "X-File-Size-KB": str(stats['file_size_kb']),
                "X-Estimated-Minutes": str(stats['estimated_time_minutes']),
                "Access-Control-Expose-Headers": "X-Preview-Image, X-Stitches, X-Colors, X-Colors-List, X-File-Size-KB, X-Estimated-Minutes"
            }
        )
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, str(e))
    
    finally:
        try:
            shutil.rmtree(temp_dir)
        except:
            pass


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "version": "12.0.0",
        "settings": {
            "fill_density_mm": 0.4,
            "underlay_density_mm": 2.0,
            "outline_stitch_mm": 1.5
        }
    }


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 70)
    print("PRODUCTION EMBROIDERY DIGITIZER v12.0")
    print("=" * 70)
    print("\nPROFESSIONAL SETTINGS:")
    print("  • Fill density: 0.4mm (industry standard - NO GAPS)")
    print("  • Underlay density: 2mm")
    print("  • Outline stitch: 1.5mm")
    print("\nSINGLE ENDPOINT: POST /digitize")
    print("  Response:")
    print("    - Body: DST file (direct download)")
    print("    - Header 'X-Preview-Image': base64 PNG for UI display")
    print("    - Header 'X-Stitches': stitch count")
    print("    - Header 'X-Colors': color count")
    print("\nAPI Docs: http://localhost:8000/docs")
    print("=" * 70)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)