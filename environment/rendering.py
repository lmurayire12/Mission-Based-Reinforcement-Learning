"""
Pygame-based visualization for Water Network Environment
Provides real-time rendering with animated water flow, leak effects, and demand heat maps
"""

import pygame
import numpy as np
from typing import TYPE_CHECKING, Optional, Tuple
import math

if TYPE_CHECKING:
    from environment.custom_env import WaterNetworkEnv


class WaterNetworkRenderer:
    """Handles visualization of the water network environment using Pygame."""
    
    # Window dimensions
    GRID_DISPLAY_SIZE = 600
    HUD_WIDTH = 250
    WINDOW_WIDTH = GRID_DISPLAY_SIZE + HUD_WIDTH
    WINDOW_HEIGHT = GRID_DISPLAY_SIZE + 100
    
    # Grid settings
    CELL_SIZE = GRID_DISPLAY_SIZE // 10  # 60 pixels per cell
    
    # Colors (RGB)
    COLORS = {
        'background': (26, 35, 50),
        'grid_line': (61, 79, 92),
        'water_optimal': (0, 150, 255),
        'water_low': (100, 200, 255),
        'water_critical': (255, 200, 0),
        'leak': (255, 50, 50),
        'pipe_healthy': (50, 150, 255),
        'pipe_degraded': (255, 165, 0),
        'pipe_failed': (80, 80, 80),
        'demand_low': (0, 255, 100),
        'demand_medium': (255, 255, 0),
        'demand_high': (255, 100, 0),
        'pressure_normal': (0, 255, 0),
        'pressure_warning': (255, 255, 0),
        'pressure_critical': (255, 0, 0),
        'reservoir': (0, 100, 200),
        'pumping_station': (0, 200, 100),
        'demand_zone': (150, 50, 150),
        'text': (255, 255, 255),
        'hud_bg': (30, 40, 55),
        'particle': (100, 200, 255)
    }
    
    def __init__(self, env: 'WaterNetworkEnv'):
        """Initialize the renderer."""
        self.env = env
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption("Smart Water Network Monitoring System")
        self.clock = pygame.time.Clock()
        
        # Fonts
        self.font_large = pygame.font.Font(None, 32)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)
        
        # Animation particles for water flow
        self.particles = []
        self.leak_particles = []
        
        # Frame counter for animations
        self.frame_count = 0
    
    def render(self):
        """Render the current state of the environment."""
        self.frame_count += 1
        
        # Handle Pygame events
        try:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return
        except pygame.error:
            # Video system not initialized or closed
            return
        
        # Fill background
        self.screen.fill(self.COLORS['background'])
        
        # Draw main grid area
        self._draw_grid()
        self._draw_water_levels()
        self._draw_infrastructure()
        self._draw_leaks()
        self._draw_demand_overlay()
        self._draw_particles()
        
        # Draw HUD (side panel)
        self._draw_hud()
        
        # Update display
        pygame.display.flip()
        self.clock.tick(self.env.metadata['render_fps'])
    
    def get_rgb_array(self) -> np.ndarray:
        """Return RGB array of current display."""
        self.render()
        # Get surface as RGB array
        rgb_array = pygame.surfarray.array3d(self.screen)
        rgb_array = np.transpose(rgb_array, (1, 0, 2))
        return rgb_array
    
    def _draw_grid(self):
        """Draw grid lines."""
        for i in range(11):  # 11 lines for 10 cells
            # Vertical lines
            pygame.draw.line(
                self.screen,
                self.COLORS['grid_line'],
                (i * self.CELL_SIZE, 0),
                (i * self.CELL_SIZE, self.GRID_DISPLAY_SIZE),
                1
            )
            # Horizontal lines
            pygame.draw.line(
                self.screen,
                self.COLORS['grid_line'],
                (0, i * self.CELL_SIZE),
                (self.GRID_DISPLAY_SIZE, i * self.CELL_SIZE),
                1
            )
    
    def _draw_water_levels(self):
        """Draw water levels in each cell with color gradient."""
        for i in range(self.env.GRID_SIZE):
            for j in range(self.env.GRID_SIZE):
                water_level = self.env.water_levels[i, j]
                
                # Calculate cell position
                x = j * self.CELL_SIZE
                y = i * self.CELL_SIZE
                
                # Color based on water level
                if water_level > 60:
                    color = self.COLORS['water_optimal']
                elif water_level > 30:
                    color = self.COLORS['water_low']
                else:
                    color = self.COLORS['water_critical']
                
                # Draw filled rectangle with transparency effect
                alpha = int(water_level * 2.55)  # 0-100 -> 0-255
                cell_surface = pygame.Surface((self.CELL_SIZE - 2, self.CELL_SIZE - 2))
                cell_surface.set_alpha(alpha)
                cell_surface.fill(color)
                self.screen.blit(cell_surface, (x + 1, y + 1))
                
                # Draw water level text (small)
                level_text = self.font_small.render(f"{int(water_level)}", True, self.COLORS['text'])
                text_rect = level_text.get_rect(center=(x + self.CELL_SIZE // 2, y + self.CELL_SIZE - 10))
                self.screen.blit(level_text, text_rect)
    
    def _draw_infrastructure(self):
        """Draw infrastructure elements (reservoirs, pumping stations, demand zones)."""
        for i in range(self.env.GRID_SIZE):
            for j in range(self.env.GRID_SIZE):
                cell_type = self.env.grid_layout[i, j]
                x = j * self.CELL_SIZE + self.CELL_SIZE // 2
                y = i * self.CELL_SIZE + self.CELL_SIZE // 2
                
                if cell_type == self.env.RESERVOIR:
                    # Draw reservoir as large circle
                    pygame.draw.circle(self.screen, self.COLORS['reservoir'], (x, y), 20, 0)
                    pygame.draw.circle(self.screen, (255, 255, 255), (x, y), 20, 2)
                    text = self.font_small.render("R", True, (255, 255, 255))
                    text_rect = text.get_rect(center=(x, y))
                    self.screen.blit(text, text_rect)
                
                elif cell_type == self.env.PUMPING_STATION:
                    # Draw pumping station as rotating gear (animated)
                    angle = (self.frame_count * 5) % 360
                    self._draw_gear(x, y, 18, angle)
                    
                    # Check if failed
                    is_failed = any(f['pos'] == (i, j) for f in self.env.equipment_failures)
                    if is_failed:
                        # Red X overlay
                        pygame.draw.line(self.screen, (255, 0, 0), (x - 15, y - 15), (x + 15, y + 15), 3)
                        pygame.draw.line(self.screen, (255, 0, 0), (x - 15, y + 15), (x + 15, y - 15), 3)
                
                elif cell_type == self.env.DEMAND_ZONE:
                    # Draw demand zone as house icon
                    self._draw_house(x, y)
    
    def _draw_gear(self, x: int, y: int, radius: int, angle: float):
        """Draw a rotating gear icon for pumping stations."""
        # Gear body
        pygame.draw.circle(self.screen, self.COLORS['pumping_station'], (x, y), radius, 0)
        
        # Gear teeth
        num_teeth = 8
        for i in range(num_teeth):
            tooth_angle = math.radians(angle + i * 360 / num_teeth)
            outer_x = x + int((radius + 5) * math.cos(tooth_angle))
            outer_y = y + int((radius + 5) * math.sin(tooth_angle))
            inner_x = x + int(radius * math.cos(tooth_angle))
            inner_y = y + int(radius * math.sin(tooth_angle))
            pygame.draw.line(self.screen, self.COLORS['pumping_station'], (inner_x, inner_y), (outer_x, outer_y), 3)
        
        # Center circle
        pygame.draw.circle(self.screen, self.COLORS['background'], (x, y), radius // 3, 0)
    
    def _draw_house(self, x: int, y: int):
        """Draw a simple house icon for demand zones."""
        size = 15
        # House body
        house_rect = pygame.Rect(x - size // 2, y - size // 4, size, size)
        pygame.draw.rect(self.screen, self.COLORS['demand_zone'], house_rect, 0)
        
        # Roof (triangle)
        roof_points = [
            (x - size // 2, y - size // 4),
            (x + size // 2, y - size // 4),
            (x, y - size)
        ]
        pygame.draw.polygon(self.screen, self.COLORS['demand_zone'], roof_points, 0)
        pygame.draw.polygon(self.screen, (255, 255, 255), roof_points, 2)
    
    def _draw_leaks(self):
        """Draw leak indicators and animations."""
        for leak in self.env.active_leaks:
            pos = leak['pos']
            severity = leak['severity']
            
            i, j = pos
            x = j * self.CELL_SIZE + self.CELL_SIZE // 2
            y = i * self.CELL_SIZE + self.CELL_SIZE // 2
            
            # Pulsating red circle
            pulse = math.sin(self.frame_count * 0.1) * 0.3 + 0.7  # 0.4 to 1.0
            radius = int((10 + severity * 0.5) * pulse)
            
            # Outer glow
            glow_surface = pygame.Surface((radius * 4, radius * 4), pygame.SRCALPHA)
            pygame.draw.circle(glow_surface, (*self.COLORS['leak'], 50), (radius * 2, radius * 2), radius * 2)
            self.screen.blit(glow_surface, (x - radius * 2, y - radius * 2))
            
            # Inner circle
            pygame.draw.circle(self.screen, self.COLORS['leak'], (x, y), radius, 0)
            
            # Spawn leak particles
            if self.frame_count % 5 == 0:
                for _ in range(int(severity * 0.2)):
                    angle = np.random.uniform(0, 2 * np.pi)
                    speed = np.random.uniform(1, 3)
                    self.leak_particles.append({
                        'x': x,
                        'y': y,
                        'vx': math.cos(angle) * speed,
                        'vy': math.sin(angle) * speed,
                        'life': 30
                    })
        
        # Update and draw leak particles
        for particle in self.leak_particles[:]:
            particle['x'] += particle['vx']
            particle['y'] += particle['vy']
            particle['vy'] += 0.2  # Gravity
            particle['life'] -= 1
            
            if particle['life'] <= 0:
                self.leak_particles.remove(particle)
            else:
                alpha = int(particle['life'] * 255 / 30)
                size = max(1, particle['life'] // 10)
                pygame.draw.circle(self.screen, (*self.COLORS['leak'], alpha), 
                                 (int(particle['x']), int(particle['y'])), size)
    
    def _draw_demand_overlay(self):
        """Draw heat map overlay for demand levels."""
        overlay = pygame.Surface((self.GRID_DISPLAY_SIZE, self.GRID_DISPLAY_SIZE), pygame.SRCALPHA)
        
        for i in range(self.env.GRID_SIZE):
            for j in range(self.env.GRID_SIZE):
                demand = self.env.demand_levels[i, j]
                
                # Color based on demand intensity
                if demand < 30:
                    color = self.COLORS['demand_low']
                elif demand < 60:
                    color = self.COLORS['demand_medium']
                else:
                    color = self.COLORS['demand_high']
                
                # Semi-transparent overlay
                alpha = int(demand * 0.8)  # Max 80 alpha
                x = j * self.CELL_SIZE
                y = i * self.CELL_SIZE
                
                pygame.draw.rect(overlay, (*color, alpha), 
                               (x + 2, y + 2, self.CELL_SIZE - 4, self.CELL_SIZE - 4), 0)
        
        self.screen.blit(overlay, (0, 0))
    
    def _draw_particles(self):
        """Draw animated water flow particles."""
        # Spawn new particles along pipes
        if self.frame_count % 3 == 0:
            for i in range(self.env.GRID_SIZE):
                for j in range(self.env.GRID_SIZE):
                    if abs(self.env.flow_rates[i, j]) > 5:  # Significant flow
                        x = j * self.CELL_SIZE + np.random.randint(10, self.CELL_SIZE - 10)
                        y = i * self.CELL_SIZE + np.random.randint(10, self.CELL_SIZE - 10)
                        
                        # Flow direction
                        flow = self.env.flow_rates[i, j]
                        vx = np.sign(flow) * np.random.uniform(0.5, 1.5)
                        vy = np.random.uniform(-0.5, 0.5)
                        
                        self.particles.append({
                            'x': x,
                            'y': y,
                            'vx': vx,
                            'vy': vy,
                            'life': 60
                        })
        
        # Update and draw particles
        for particle in self.particles[:]:
            particle['x'] += particle['vx']
            particle['y'] += particle['vy']
            particle['life'] -= 1
            
            if particle['life'] <= 0 or not (0 <= particle['x'] < self.GRID_DISPLAY_SIZE and 
                                            0 <= particle['y'] < self.GRID_DISPLAY_SIZE):
                self.particles.remove(particle)
            else:
                alpha = int(particle['life'] * 255 / 60)
                pygame.draw.circle(self.screen, (*self.COLORS['particle'], alpha),
                                 (int(particle['x']), int(particle['y'])), 2)
    
    def _draw_hud(self):
        """Draw HUD (Heads-Up Display) with system metrics."""
        hud_x = self.GRID_DISPLAY_SIZE + 10
        hud_y = 10
        
        # HUD background
        hud_rect = pygame.Rect(self.GRID_DISPLAY_SIZE, 0, self.HUD_WIDTH, self.WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, self.COLORS['hud_bg'], hud_rect, 0)
        
        # Title
        title = self.font_large.render("System Status", True, self.COLORS['text'])
        self.screen.blit(title, (hud_x, hud_y))
        hud_y += 40
        
        # Separator line
        pygame.draw.line(self.screen, self.COLORS['grid_line'], 
                        (hud_x, hud_y), (hud_x + 230, hud_y), 2)
        hud_y += 15
        
        # Metrics
        metrics = [
            ("Water Level", f"{np.mean(self.env.water_levels):.1f}%"),
            ("Pressure", f"{np.mean(self.env.pressure_readings):.1f} PSI"),
            ("Active Leaks", f"{len(self.env.active_leaks)} ⚠️" if len(self.env.active_leaks) > 0 else "0 ✓"),
            ("Demand Met", f"{np.mean(self.env.demand_satisfaction_history[-10:]) * 100:.1f}%" 
                          if self.env.demand_satisfaction_history else "N/A"),
            ("Water Saved", f"{max(0, 1000 - self.env.total_water_consumed):.0f} L"),
            ("Leaked", f"{self.env.total_water_leaked:.0f} L"),
            ("Pipe Health", f"{np.mean(self.env.pipe_health) * 100:.1f}%"),
            ("Failures", f"{len(self.env.equipment_failures)}"),
        ]
        
        for label, value in metrics:
            # Label
            label_text = self.font_small.render(label + ":", True, self.COLORS['text'])
            self.screen.blit(label_text, (hud_x, hud_y))
            
            # Value (right-aligned)
            value_text = self.font_medium.render(str(value), True, self.COLORS['water_optimal'])
            self.screen.blit(value_text, (hud_x + 140, hud_y - 2))
            
            hud_y += 30
        
        # Separator
        hud_y += 10
        pygame.draw.line(self.screen, self.COLORS['grid_line'], 
                        (hud_x, hud_y), (hud_x + 230, hud_y), 2)
        hud_y += 15
        
        # Episode info
        episode_title = self.font_medium.render("Episode Info", True, self.COLORS['text'])
        self.screen.blit(episode_title, (hud_x, hud_y))
        hud_y += 30
        
        # Time
        hour = self.env.timestep % 24
        day = self.env.timestep // 24 + 1
        time_text = self.font_small.render(f"Day {day}, {hour:02d}:00", True, self.COLORS['text'])
        self.screen.blit(time_text, (hud_x, hud_y))
        hud_y += 25
        
        # Step
        step_text = self.font_small.render(f"Step: {self.env.timestep} / {self.env.max_timesteps}", 
                                          True, self.COLORS['text'])
        self.screen.blit(step_text, (hud_x, hud_y))
        hud_y += 30
        
        # Legend at bottom
        hud_y = self.WINDOW_HEIGHT - 200
        legend_title = self.font_medium.render("Legend", True, self.COLORS['text'])
        self.screen.blit(legend_title, (hud_x, hud_y))
        hud_y += 30
        
        legend_items = [
            (self.COLORS['reservoir'], "Reservoir"),
            (self.COLORS['pumping_station'], "Pump Station"),
            (self.COLORS['demand_zone'], "Demand Zone"),
            (self.COLORS['leak'], "Leak")
        ]
        
        for color, name in legend_items:
            pygame.draw.circle(self.screen, color, (hud_x + 10, hud_y + 7), 6, 0)
            text = self.font_small.render(name, True, self.COLORS['text'])
            self.screen.blit(text, (hud_x + 25, hud_y))
            hud_y += 22
    
    def close(self):
        """Clean up Pygame resources."""
        pygame.quit()
