#!/usr/bin/env python3
# optimized_MA_DRL_NOMA_VEC.py - Task-Based Player Architecture with Static Inputs

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import random
import math
import time
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

class OptimizedMADRLNOMAVEC:
    """Multi-Agent DRL with NOMA for VEC - Task-Based Player Architecture"""

    def __init__(self, num_vehicles=None, max_total_tasks=None):
        self.load_static_inputs()
        
        if num_vehicles is not None:
            self.num_vehicles = min(num_vehicles, 250)
        if max_total_tasks is not None:
            self.max_total_tasks = max_total_tasks

        self.results = None
        self.env = None
        
        # Available agent behaviors (determined AFTER decision)
        self.agent_behaviors = ['selfish', 'competitive', 'opportunistic', 'mixed']
        
        # Tracking
        self.task_details = []
        self.latency_details = []
        self.decision_counts = {'local': 0, 'v2v': 0, 'v2i': 0}
        self.behavior_counts = {b: 0 for b in self.agent_behaviors}

    def load_static_inputs(self):
        """Load static inputs - hardcoded for balanced distribution"""
        # Basic parameters
        self.num_vehicles = 30
        self.max_total_tasks = 10000
        
        # Network parameters
        self.network_reliability = 0.96
        self.resource_availability = 0.94
        self.congestion_factor = 0.12
        
        # Static RSU configuration (4 RSUs with varied capabilities)
        self.static_rsus = [
            {
                'id': 0,
                'position': 125,
                'capacity': 25e9,  # 25 GHz
                'pricing_strategy': 'dynamic',
                'current_load': 0.0,
                'max_users': 12,
                'service_quality': 0.85,
                'fixed_cost_per_mb': 0.02,
                'queue_length': 0,
                'max_queue': 20e9,
                'overload_count': 0,
                'failure_rate': 0.03
            },
            {
                'id': 1,
                'position': 375,
                'capacity': 20e9,  # 20 GHz
                'pricing_strategy': 'fixed',
                'current_load': 0.0,
                'max_users': 10,
                'service_quality': 0.80,
                'fixed_cost_per_mb': 0.018,
                'queue_length': 0,
                'max_queue': 16e9,
                'overload_count': 0,
                'failure_rate': 0.04
            },
            {
                'id': 2,
                'position': 625,
                'capacity': 28e9,  # 28 GHz (high capacity)
                'pricing_strategy': 'auction',
                'current_load': 0.0,
                'max_users': 15,
                'service_quality': 0.90,
                'fixed_cost_per_mb': 0.025,
                'queue_length': 0,
                'max_queue': 22e9,
                'overload_count': 0,
                'failure_rate': 0.02
            },
            {
                'id': 3,
                'position': 875,
                'capacity': 18e9,  # 18 GHz (lower capacity)
                'pricing_strategy': 'dynamic',
                'current_load': 0.0,
                'max_users': 8,
                'service_quality': 0.75,
                'fixed_cost_per_mb': 0.015,
                'queue_length': 0,
                'max_queue': 14e9,
                'overload_count': 0,
                'failure_rate': 0.05
            }
        ]
        
        # Static vehicle configuration (30 vehicles with varied capabilities)
        # Mix: 8 aggressive, 15 moderate, 7 conservative vehicles
        self.static_vehicles = []
        
        # Aggressive vehicles (0-7) - positioned at start
        for i in range(8):
            self.static_vehicles.append({
                'id': i,
                'position': i * 100 + 30,
                'velocity': 55 + i * 3,
                'capacity': 4.8e9 + i * 0.35e9,  # 4.8-7.3 GHz
                'battery_level': random.randint(20, 100),
                'transmission_power': 27 + i * 0.6,
                'reputation_score': 0.88 + i * 0.015,
                'trust_network': set(),
                'player_type': 'aggressive'
            })

        # Moderate vehicles (8-22) - middle positions
        for i in range(15):
            self.static_vehicles.append({
                'id': 8 + i,
                'position': 150 + i * 65 + 20,
                'velocity': 45 + i * 1.8,
                'capacity': 3.0e9 + i * 0.22e9,  # 3.0-6.3 GHz
                'battery_level': random.randint(20, 100),
                'transmission_power': 20 + i * 0.5,
                'reputation_score': 0.75 + i * 0.012,
                'trust_network': set(),
                'player_type': 'moderate'
            })

        # Conservative vehicles (23-29) - end positions
        for i in range(7):
            self.static_vehicles.append({
                'id': 23 + i,
                'position': 700 + i * 40,
                'velocity': 35 + i * 2.5,
                'capacity': 1.6e9 + i * 0.18e9,  # 1.6-2.9 GHz
                'battery_level': random.randint(20, 100),
                'transmission_power': 14 + i * 0.7,
                'reputation_score': 0.65 + i * 0.018,
                'trust_network': set(),
                'player_type': 'conservative'
            })

    def _generate_balanced_tasks(self, vehicle_id, vehicle_capacity, vehicle_player_type):
        """Generate tasks with distribution based on vehicle player type"""
        tasks = []

        # Determine number of tasks based on vehicle capacity (fixed 250 tasks per vehicle)
        num_tasks = 100


        # Target distribution based on vehicle player type
        if vehicle_player_type == 'aggressive':
            target_aggressive = int(num_tasks * 0.70)  # 70% aggressive
            target_moderate = int(num_tasks * 0.20)    # 20% moderate
            target_conservative = num_tasks - target_aggressive - target_moderate  # 10% conservative
        elif vehicle_player_type == 'moderate':
            target_aggressive = int(num_tasks * 0.25)  # 25% aggressive
            target_moderate = int(num_tasks * 0.50)    # 50% moderate
            target_conservative = num_tasks - target_aggressive - target_moderate  # 25% conservative
        else:  # conservative
            target_aggressive = int(num_tasks * 0.10)  # 10% aggressive
            target_moderate = int(num_tasks * 0.20)    # 20% moderate
            target_conservative = num_tasks - target_aggressive - target_moderate  # 70% conservative

        counts = {'aggressive': 0, 'moderate': 0, 'conservative': 0}

        for j in range(num_tasks):
            # Decide task type based on targets
            if counts['aggressive'] < target_aggressive:
                task_type = 'aggressive'
            elif counts['moderate'] < target_moderate:
                task_type = 'moderate'
            elif counts['conservative'] < target_conservative:
                task_type = 'conservative'
            else:
                task_type = random.choice(['aggressive', 'moderate', 'conservative'])

            counts[task_type] += 1
            
            # Set task parameters based on type with more varied deadlines
            if task_type == 'aggressive':
                task_deadline = random.choice([0.05, 0.1, 0.15, 0.2, 0.3, 0.5])
                task_value = random.uniform(7.0, 10.0)
                data_size = random.choice([100e6, 250e6, 500e6])
                cpu_cycles = random.uniform(2e8, 5e8)
                task_competition_level = random.uniform(0.80, 0.95)
                task_selfishness = random.uniform(0.80, 0.95)
                task_risk_tolerance = random.uniform(0.70, 0.90)
            elif task_type == 'moderate':
                task_deadline = random.choice([0.3, 0.5, 0.8, 1.0, 1.5, 2.0])
                task_value = random.uniform(4.0, 7.5)
                data_size = random.choice([50e6, 100e6, 250e6])
                cpu_cycles = random.uniform(1e8, 3e8)
                task_competition_level = random.uniform(0.50, 0.70)
                task_selfishness = random.uniform(0.50, 0.70)
                task_risk_tolerance = random.uniform(0.40, 0.60)
            else:  # conservative
                task_deadline = random.choice([1.0, 1.5, 2.0, 2.5, 3.0])
                task_value = random.uniform(1.0, 4.5)
                data_size = random.choice([25e6, 50e6, 100e6])
                cpu_cycles = random.uniform(0.5e8, 2e8)
                task_competition_level = random.uniform(0.20, 0.50)
                task_selfishness = random.uniform(0.30, 0.50)
                task_risk_tolerance = random.uniform(0.20, 0.40)

            # Calculate priority based on emergency and delay tolerance
            # Emergency factor: high value + tight deadline = high emergency
            emergency_factor = (task_value / 10.0) * (1.0 - min(task_deadline / 2.0, 1.0))
            # Delay tolerance: tasks with shorter deadlines need higher priority
            delay_tolerance = 1.0 - min(task_deadline / 2.0, 1.0)
            # Combined priority score (0-1 scale)
            priority_score = (emergency_factor * 0.6 + delay_tolerance * 0.4)
            # Convert to 1-5 scale
            task_priority = max(1, min(5, int(priority_score * 5) + 1))
            
            # Create more descriptive task ID including vehicle player type
            vehicle_type_abbrev = vehicle_player_type[:3].capitalize()  # 'Agg', 'Mod', 'Con'
            task = {
                'id': f'V{vehicle_id}_{vehicle_type_abbrev}_T{j}',
                'data_size': data_size,
                'cpu_cycles': cpu_cycles,
                'max_delay': task_deadline,
                'priority': task_priority,
                'value': task_value,
                'deadline_penalty': random.uniform(0.5, 2.0),
                'resource_demand': random.uniform(0.1, 1.0),
                'interference_sensitivity': random.uniform(0.2, 0.8),
                'player_type': task_type,
                'competition_level': task_competition_level,
                'selfishness': task_selfishness,
                'risk_tolerance': task_risk_tolerance,
                'agent_behavior': None,
                'utility_history': []
            }
            tasks.append(task)
        
        return tasks

    def _calculate_vehicle_average_behavior(self, vehicle):
        """Calculate vehicle's average behavior from its tasks"""
        if not vehicle['tasks']:
            vehicle['avg_player_type'] = 'moderate'
            vehicle['avg_competition_level'] = 0.5
            vehicle['avg_selfishness'] = 0.5
            vehicle['avg_risk_tolerance'] = 0.5
            vehicle['task_type_distribution'] = {'aggressive': 0, 'moderate': 0, 'conservative': 0}
            return

        type_counts = {'aggressive': 0, 'moderate': 0, 'conservative': 0}
        total_competition = 0.0
        total_selfishness = 0.0
        total_risk = 0.0

        for task in vehicle['tasks']:
            type_counts[task['player_type']] += 1
            total_competition += task['competition_level']
            total_selfishness += task['selfishness']
            total_risk += task['risk_tolerance']

        vehicle['avg_player_type'] = max(type_counts, key=type_counts.get)
        num_tasks = len(vehicle['tasks'])
        vehicle['avg_competition_level'] = total_competition / num_tasks
        vehicle['avg_selfishness'] = total_selfishness / num_tasks
        vehicle['avg_risk_tolerance'] = total_risk / num_tasks
        vehicle['task_type_distribution'] = type_counts

    def _create_optimized_environment(self):
        """Create VEC environment with static inputs"""
        # Use static RSUs
        self.rsus = [rsu.copy() for rsu in self.static_rsus]

        # Randomly assign player types to vehicles for realistic distribution
        player_types = ['aggressive'] * 8 + ['moderate'] * 15 + ['conservative'] * 7
        random.shuffle(player_types)  # Randomize the assignment

        # Use static vehicles and generate balanced tasks
        self.vehicles = []
        for i, static_vehicle in enumerate(self.static_vehicles):
            vehicle = static_vehicle.copy()
            vehicle['player_type'] = player_types[i]  # Assign randomized player type
            vehicle['tasks_assigned'] = 0
            vehicle['tasks_completed'] = 0
            vehicle['tasks_failed'] = 0
            vehicle['total_utility'] = 0.0
            vehicle['decision_distribution'] = {'local': 0, 'v2v': 0, 'v2i': 0}
            # Add different current CPU load for each vehicle (20-80% of capacity)
            vehicle['current_load'] = random.uniform(0.2, 0.8) * vehicle['capacity']

            # Generate variable tasks for this vehicle (50-300 tasks)
            vehicle['tasks'] = self._generate_balanced_tasks(vehicle['id'], vehicle['capacity'], vehicle['player_type'])

            # Calculate average behavior
            self._calculate_vehicle_average_behavior(vehicle)

            self.vehicles.append(vehicle)

    def initialize_optimized_simulation(self):
        """Initialize simulation"""
        print("OPTIMIZED MA-DRL-NOMA VEC SIMULATION")
        print("=" * 75)
        print(f"   - Total Vehicles: {self.num_vehicles}")
        print(f"   - Task-Based Player Architecture")
        print(f"   - Balanced task distribution: 30% aggressive, 40% moderate, 30% conservative")
        print(f"   - Agent behavior determined after decision execution")
        
        self._create_optimized_environment()

        total_tasks = sum(len(v['tasks']) for v in self.vehicles)
        print(f"   - Total tasks generated: {total_tasks}")
        print(f"✅ Environment created successfully")

        # Verify all vehicles and tasks exist and print task IDs per vehicle explicitly for vehicles 0 to 29
        print("\n📝 Task IDs per Vehicle:")
        total_vehicles_printed = 0
        total_tasks_printed = 0
        for vehicle_id in range(30):
            vehicle = next((v for v in self.vehicles if v['id'] == vehicle_id), None)
            if vehicle is None:
                print(f"Warning: Vehicle {vehicle_id} not found in environment.")
                continue
            if not vehicle['tasks']:
                print(f"Warning: Vehicle {vehicle_id} has no tasks assigned.")
            print(f"Vehicle {vehicle['id']}:")
            for task in vehicle['tasks']:
                task_data = {
                    'task_id': task['id'],
                    'vehicle_id': vehicle['id']
                }
                print(f"  {task_data}")
                total_tasks_printed += 1
            total_vehicles_printed += 1
        print(f"\nTotal vehicles printed: {total_vehicles_printed}")
        print(f"Total tasks printed: {total_tasks_printed}")

    def _calculate_task_urgency(self, task):
        """Calculate task urgency"""
        priority_weight = task['priority'] / 5.0
        deadline_weight = 1.0 - min(task['max_delay'] / 2.0, 1.0)
        value_weight = min(task['value'] / 10.0, 1.0)
        return (priority_weight * 0.4 + deadline_weight * 0.4 + value_weight * 0.2)

    def _evaluate_local_for_task(self, vehicle, task, requirements):
        """Evaluate local processing feasibility considering current load"""
        battery_score = vehicle['battery_level'] / 100.0
        if battery_score < 0.2:
            battery_score = 0.1

        # Calculate available capacity considering current load
        available_capacity = vehicle['capacity'] - vehicle['current_load']
        if available_capacity <= 0:
            return {
                'possible': False,
                'score': 0.0,
                'estimated_delay': float('inf'),
                'estimated_energy': 0,
                'estimated_cost': 0.0
            }

        estimated_time = task['cpu_cycles'] / available_capacity
        can_meet_deadline = estimated_time <= task['max_delay']
        time_score = min(task['max_delay'] / estimated_time, 1.0) if can_meet_deadline else 0.0

        capacity_utilization = requirements['computation_intensity'] / (available_capacity / 1e9)
        capacity_score = 1.0 - min(capacity_utilization, 1.0)

        # Reduce score if vehicle is heavily loaded
        load_factor = vehicle['current_load'] / vehicle['capacity']
        load_penalty = 1.0 - (load_factor * 0.5)  # Penalty for high load

        final_score = (battery_score * 0.3 + time_score * 0.4 + capacity_score * 0.3) * load_penalty

        return {
            'possible': can_meet_deadline and battery_score > 0.2 and available_capacity > task['cpu_cycles'] * 0.1,
            'score': final_score,
            'estimated_delay': estimated_time,
            'estimated_energy': task['cpu_cycles'] * 1e-9,
            'estimated_cost': 0.0
        }

    def _find_capable_neighbors(self, vehicle, task):
        """Find neighbors with sufficient capacity considering current load"""
        capable_neighbors = []
        vehicle_pos = vehicle['position']

        for neighbor in self.vehicles:
            if neighbor['id'] == vehicle['id']:
                continue

            distance = abs(neighbor['position'] - vehicle_pos)
            if distance > 300:
                continue

            neighbor_capacity_free = max(0, neighbor['capacity'] - neighbor['current_load'])

            if neighbor_capacity_free < task['cpu_cycles'] * 0.5:
                continue

            if neighbor.get('reputation_score', 0.5) < 0.4:
                continue

            capability_score = (
                (neighbor_capacity_free / task['cpu_cycles']) * 0.4 +
                (1.0 - distance / 300.0) * 0.3 +
                neighbor.get('reputation_score', 0.5) * 0.3
            )

            capable_neighbors.append({
                'id': neighbor['id'],
                'position': neighbor['position'],
                'capacity': neighbor['capacity'],
                'distance': distance,
                'capability_score': capability_score,
                'reputation': neighbor.get('reputation_score', 0.5)
            })

        return capable_neighbors

    def _evaluate_v2v_for_task(self, vehicle, task, requirements):
        """Evaluate V2V processing feasibility"""
        available_neighbors = self._find_capable_neighbors(vehicle, task)
        
        if not available_neighbors:
            return {
                'possible': False,
                'score': 0.0,
                'estimated_delay': float('inf'),
                'estimated_energy': 0,
                'estimated_cost': 0,
                'num_competitors': 0
            }
        
        best_neighbor = max(available_neighbors, key=lambda n: n['capability_score'])
        
        transmission_time = task['data_size'] / (50e6)
        processing_time = task['cpu_cycles'] / best_neighbor['capacity']
        total_time = transmission_time + processing_time
        
        can_meet_deadline = total_time <= task['max_delay']
        time_score = min(task['max_delay'] / total_time, 1.0) if can_meet_deadline else 0.0
        
        noma_efficiency = 0.8 - random.uniform(0, 0.2)
        v2v_cost = task['data_size'] * 0.003 * (2.0 - noma_efficiency)
        
        return {
            'possible': can_meet_deadline and noma_efficiency > 0.5,
            'score': time_score * noma_efficiency,
            'estimated_delay': total_time,
            'estimated_energy': task['cpu_cycles'] * 1e-9 * 0.7,
            'estimated_cost': v2v_cost,
            'best_neighbor': best_neighbor,
            'num_competitors': len(available_neighbors)
        }

    def _evaluate_v2i_for_task(self, vehicle, task, requirements):
        """Evaluate V2I processing feasibility"""
        best_rsu = None
        best_rsu_score = -1
        
        for rsu in self.rsus:
            distance = abs(vehicle['position'] - rsu['position'])
            if distance > 500:
                continue
            
            load_ratio = rsu['current_load'] / rsu['capacity']
            queue_ratio = rsu['queue_length'] / rsu['max_queue']
            
            if load_ratio > 0.95 or queue_ratio > 0.9:
                continue
            
            availability = 1.0 - load_ratio
            reliability = 1.0 - rsu['failure_rate']
            distance_score = 1.0 - min(distance / 500.0, 1.0)
            
            rsu_score = (availability * 0.4 + reliability * 0.3 + distance_score * 0.3)
            
            if rsu_score > best_rsu_score:
                best_rsu_score = rsu_score
                best_rsu = rsu
        
        if not best_rsu:
            return {
                'possible': False,
                'score': 0.0,
                'estimated_delay': float('inf'),
                'estimated_energy': 0,
                'estimated_cost': 0
            }
        
        transmission_time = task['data_size'] / (100e6)
        queue_delay = best_rsu['queue_length'] / best_rsu['capacity']
        processing_time = task['cpu_cycles'] / best_rsu['capacity']
        total_time = transmission_time + queue_delay + processing_time
        
        can_meet_deadline = total_time <= task['max_delay']
        time_score = min(task['max_delay'] / total_time, 1.0) if can_meet_deadline else 0.0
        
        dynamic_price = 0.02 * (1.0 + best_rsu['current_load'] / best_rsu['capacity'])
        total_cost = task['data_size'] * dynamic_price / 1e6
        
        cost_score = 1.0 if requirements['is_critical'] else max(0, 1.0 - total_cost / 5.0)
        
        return {
            'possible': can_meet_deadline and best_rsu_score > 0.3,
            'score': time_score * best_rsu_score * cost_score,
            'estimated_delay': total_time,
            'estimated_energy': task['cpu_cycles'] * 1e-9 * 0.4,
            'estimated_cost': total_cost,
            'selected_rsu': best_rsu
        }

    def _calculate_option_utility(self, task, option_feas, option_type, requirements):
        """Calculate utility for a processing option considering cost, reward, and Nash equilibrium"""
        if not option_feas['possible']:
            return float('-inf')

        # Base reward: task value if successful
        reward = task['value']

        # Cost components
        monetary_cost = option_feas['estimated_cost']
        energy_cost = option_feas['estimated_energy']
        delay_penalty = 0

        # Delay penalty based on deadline violation risk
        if option_feas['estimated_delay'] > task['max_delay']:
            delay_penalty = task['deadline_penalty'] * (option_feas['estimated_delay'] / task['max_delay'] - 1)

        # Nash equilibrium considerations
        nash_factor = 1.0

        if option_type == 'v2v':
            # Competition factor: higher competition reduces utility
            num_competitors = option_feas.get('num_competitors', 0)
            competition_penalty = min(num_competitors * 0.1, 0.5)  # Max 50% penalty
            nash_factor *= (1.0 - competition_penalty)

            # Cooperation bonus: better reputation increases utility
            reputation_bonus = option_feas.get('best_neighbor', {}).get('reputation', 0.5) - 0.5
            nash_factor *= (1.0 + reputation_bonus * 0.2)

        elif option_type == 'v2i':
            # Infrastructure reliability factor
            rsu_reliability = option_feas.get('selected_rsu', {}).get('service_quality', 0.8)
            nash_factor *= rsu_reliability

            # Load balancing consideration
            rsu_load = option_feas.get('selected_rsu', {}).get('current_load', 0) / option_feas.get('selected_rsu', {}).get('capacity', 1)
            if rsu_load > 0.8:
                nash_factor *= 0.8  # Penalty for overloaded RSU

        # Risk tolerance adjustment
        risk_penalty = (1.0 - task['risk_tolerance']) * 0.1  # Conservative tasks prefer safer options

        # Selfishness factor: selfish tasks prefer local processing
        selfishness_penalty = 0
        if option_type != 'local' and task['selfishness'] > 0.7:
            selfishness_penalty = task['selfishness'] * 0.2

        # Competition level: competitive tasks prefer V2V
        competition_bonus = 0
        if option_type == 'v2v' and task['competition_level'] > 0.7:
            competition_bonus = task['competition_level'] * 0.15

        # Calculate final utility
        utility = (
            reward * 0.4 +  # 40% weight on reward
            (-monetary_cost) * 0.25 +  # 25% weight on cost (negative)
            (-energy_cost * 1000) * 0.15 +  # 15% weight on energy (scaled)
            (-delay_penalty) * 0.1 +  # 10% weight on delay
            nash_factor * 0.05 +  # 5% weight on Nash equilibrium
            (-risk_penalty) * 0.03 +  # 3% weight on risk
            (-selfishness_penalty) * 0.01 +  # 1% weight on selfishness
            competition_bonus * 0.01  # 1% weight on competition
        )

        return utility

    def _select_best_option_for_task(self, task, requirements, local_feas, v2v_feas, v2i_feas):
        """Select processing option using utility-based decision making with cost consideration"""

        # Calculate utilities for each feasible option
        local_utility = self._calculate_option_utility(task, local_feas, 'local', requirements)
        v2v_utility = self._calculate_option_utility(task, v2v_feas, 'v2v', requirements)
        v2i_utility = self._calculate_option_utility(task, v2i_feas, 'v2i', requirements)

        # Find the option with maximum utility
        utilities = {
            'local': local_utility,
            'v2v': v2v_utility,
            'v2i': v2i_utility
        }
        best_decision = max(utilities, key=utilities.get)
        return best_decision

    def _determine_agent_behavior(self, task, decision, requirements, local_feas, v2v_feas, v2i_feas):
        """Classify agent behavior AFTER decision is made with balanced distribution"""

        # Add randomness to create more diverse behaviors
        behavior_random = random.random()

        if decision == 'local':
            # Conditions for selfish behavior
            if v2v_feas['possible'] and v2v_feas['score'] > local_feas['score'] + 0.1:
                return 'selfish'
            elif v2i_feas['possible'] and v2i_feas['score'] > local_feas['score'] + 0.1:
                return 'selfish'
            elif requirements['urgency_level'] < 0.5 and local_feas['score'] < 0.7:
                return 'selfish'
            elif task['selfishness'] > 0.7 and behavior_random < 0.3:
                return 'selfish'
            else:
                return 'mixed'

        elif decision == 'v2v':
            num_competitors = v2v_feas.get('num_competitors', 0)
            neighbor_reputation = v2v_feas.get('best_neighbor', {}).get('reputation', 1.0)

            # Competitive conditions
            if num_competitors > 1:
                return 'competitive'
            elif neighbor_reputation < 0.8:
                return 'competitive'
            elif task['competition_level'] > 0.5 and behavior_random < 0.6:
                return 'competitive'
            elif requirements['urgency_level'] > 0.5 and num_competitors > 0:
                return 'competitive'
            else:
                return 'mixed'

        elif decision == 'v2i':
            rsu_load = v2i_feas.get('selected_rsu', {}).get('current_load', 0) / v2i_feas.get('selected_rsu', {}).get('capacity', 1)

            # Opportunistic conditions
            if local_feas['possible'] and local_feas['score'] > local_feas['score'] * 0.8:
                return 'opportunistic'
            elif v2v_feas['possible'] and v2v_feas['score'] > v2i_feas['score'] * 0.8:
                return 'opportunistic'
            elif rsu_load > 0.7:
                return 'opportunistic'
            elif v2i_feas['estimated_cost'] > 1.5 and not requirements['is_critical']:
                return 'opportunistic'
            elif task['risk_tolerance'] > 0.7 and behavior_random < 0.3:
                return 'opportunistic'
            else:
                return 'mixed'

        # Default mixed behavior
        return 'mixed'

    def intelligent_decision_making(self, vehicle, task):
        """Make intelligent decision and determine agent behavior"""
        
        task_requirements = {
            'computation_intensity': task['cpu_cycles'] / 1e9,
            'data_intensity': task['data_size'] / 1e6,
            'urgency_level': self._calculate_task_urgency(task),
            'can_be_delayed': task['max_delay'] > 1.0,
            'requires_high_bandwidth': task['data_size'] > 100e6,
            'is_critical': task['priority'] >= 4,
            'complexity_score': task['cpu_cycles'] / task['data_size']
        }
        
        local_feasibility = self._evaluate_local_for_task(vehicle, task, task_requirements)
        v2v_feasibility = self._evaluate_v2v_for_task(vehicle, task, task_requirements)
        v2i_feasibility = self._evaluate_v2i_for_task(vehicle, task, task_requirements)
        
        decision = self._select_best_option_for_task(
            task, task_requirements, local_feasibility, v2v_feasibility, v2i_feasibility
        )
        
        agent_behavior = self._determine_agent_behavior(
            task, decision, task_requirements, local_feasibility, v2v_feasibility, v2i_feasibility
        )
        
        return decision, agent_behavior, local_feasibility, v2v_feasibility, v2i_feasibility

    def execute_task(self, vehicle, task, decision):
        """Execute task and return results"""
        base_energy = task['cpu_cycles'] * 1e-9
        base_time = task['cpu_cycles'] / vehicle['capacity']

        if decision == 'local':
            execution_time = base_time
            energy_cost = base_energy * 0.9
            # Cost is zero for local execution as per user request
            monetary_cost = 0.0
        elif decision == 'v2v':
            execution_time = base_time * 0.6 * (1.0 + random.uniform(0, 0.3))
            energy_cost = base_energy * 0.7
            # Use consistent V2V cost calculation with NOMA efficiency
            noma_efficiency = 0.8 - random.uniform(0, 0.2)
            monetary_cost = task['data_size'] * 0.003 * (2.0 - noma_efficiency) / 1e6
        elif decision == 'v2i':
            execution_time = base_time * 0.3 * (1.0 + random.uniform(0, 0.2))
            energy_cost = base_energy * 0.4
            # Use dynamic pricing for V2I based on RSU load
            # Find the best RSU for this vehicle (simplified)
            best_rsu_load_factor = 0.3 + random.uniform(0, 0.4)  # Simulate load factor
            dynamic_price = 0.02 * (1.0 + best_rsu_load_factor)
            monetary_cost = task['data_size'] * dynamic_price / 1e6

        success = random.random() < 0.92 and execution_time <= task['max_delay']

        if not success:
            execution_time *= 1.5
            energy_cost *= 1.2
            monetary_cost *= 1.1

        return execution_time, energy_cost, monetary_cost, success

    def run_simulation(self):
        """Run complete simulation"""
        print("\nEXECUTING SIMULATION")
        print("=" * 60)

        results = {
            'total_tasks': 0,
            'successful_tasks': 0,
            'total_energy': 0.0,
            'total_cost': 0.0,
            'total_delay': 0.0,
            'total_offloading_time': 0.0,
            'total_execution_time': 0.0
        }

        # Initialize V2I tracking variables
        v2i_requests = 0
        v2i_success = 0
        v2i_failed = 0
        v2i_offload_times = []
        v2i_downlink_times = []
        v2i_exec_times = []

        # Initialize lists for time metrics
        v2v_offloading_times = []
        v2v_execution_times = []
        v2i_offloading_times = []
        v2i_execution_times = []
        local_execution_times = []
        
        for vehicle in self.vehicles:
            # Process all tasks for each vehicle
            tasks_to_process = vehicle['tasks']
            
            for task in tasks_to_process:
                results['total_tasks'] += 1
                
                decision, agent_behavior, local_feas, v2v_feas, v2i_feas = self.intelligent_decision_making(vehicle, task)

                if decision == 'v2i':
                    v2i_requests += 1

                self.decision_counts[decision] += 1
                self.behavior_counts[agent_behavior] += 1

                # Calculate offloading and execution times
                if decision == 'local':
                    offloading_time = 0.0
                    execution_time = local_feas['estimated_delay']
                elif decision == 'v2v':
                    transmission_time = task['data_size'] / (50e6)
                    processing_time = task['cpu_cycles'] / v2v_feas['best_neighbor']['capacity']
                    offloading_time = transmission_time
                    execution_time = processing_time
                elif decision == 'v2i':
                    transmission_time = task['data_size'] / (100e6)
                    queue_delay = v2i_feas['selected_rsu']['queue_length'] / v2i_feas['selected_rsu']['capacity']
                    processing_time = task['cpu_cycles'] / v2i_feas['selected_rsu']['capacity']
                    offloading_time = transmission_time + queue_delay
                    execution_time = processing_time

                # Append to time lists
                if decision == 'local':
                    local_execution_times.append(execution_time)
                elif decision == 'v2v':
                    v2v_offloading_times.append(offloading_time)
                    v2v_execution_times.append(execution_time)
                elif decision == 'v2i':
                    v2i_offloading_times.append(offloading_time)
                    v2i_execution_times.append(execution_time)

                # Update load before execution
                if decision == 'local':
                    vehicle['current_load'] += task['cpu_cycles']
                elif decision == 'v2v' and v2v_feas.get('best_neighbor'):
                    neighbor_id = v2v_feas['best_neighbor']['id']
                    for v in self.vehicles:
                        if v['id'] == neighbor_id:
                            v['current_load'] += task['cpu_cycles']
                            break

                exec_time, energy_cost, monetary_cost, success = self.execute_task(vehicle, task, decision)

                if decision == 'v2i':
                    if success:
                        v2i_success += 1
                    else:
                        v2i_failed += 1
                    v2i_offload_times.append(offloading_time)
                    v2i_downlink_times.append(offloading_time)  # assume same as offloading
                    v2i_exec_times.append(execution_time)

                if success:
                    results['successful_tasks'] += 1
                    vehicle['tasks_completed'] += 1
                    # Subtract load after successful execution
                    if decision == 'local':
                        vehicle['current_load'] -= task['cpu_cycles']
                    elif decision == 'v2v':
                        for v in self.vehicles:
                            if v['id'] == neighbor_id:
                                v['current_load'] -= task['cpu_cycles']
                                break
                else:
                    vehicle['tasks_failed'] += 1
                    # For failed tasks, keep the load (simulating resource consumption even on failure)
                
                results['total_energy'] += energy_cost
                results['total_cost'] += monetary_cost
                results['total_delay'] += exec_time
                results['total_offloading_time'] += offloading_time
                results['total_execution_time'] += execution_time
                
                vehicle['decision_distribution'][decision] += 1
                vehicle['tasks_assigned'] += 1
                
                urgency = self._calculate_task_urgency(task)
                
                # Update RSU load if V2I decision
                selected_rsu_id = None
                if decision == 'v2i' and v2i_feas.get('selected_rsu'):
                    selected_rsu_id = v2i_feas['selected_rsu']['id']
                    # Update RSU current load
                    for rsu in self.rsus:
                        if rsu['id'] == selected_rsu_id:
                            rsu['current_load'] += task['cpu_cycles']
                            break

                task_detail = {
                    'task_id': task['id'],
                    'vehicle_id': vehicle['id'],
                    'player_type': task['player_type'],
                    'competition_level': task['competition_level'],
                    'selfishness': task['selfishness'],
                    'risk_tolerance': task['risk_tolerance'],
                    'priority': task['priority'],
                    'data_size': task['data_size'],
                    'cpu_cycles': task['cpu_cycles'],
                    'max_delay': task['max_delay'],
                    'value': task['value'],
                    'urgency': urgency,
                    'decision': decision,
                    'agent_behavior': agent_behavior,
                    'success': success,
                    'utility': task['value'] if success else -task['deadline_penalty'],
                    'energy': energy_cost,
                    'cost': monetary_cost,
                    'delay': exec_time,
                    'offloading_time': offloading_time,
                    'execution_time': execution_time,
                    'bandwidth_used': task['data_size'] / exec_time if exec_time > 0 else 0,
                    'local_feasible': 'Yes' if local_feas['possible'] else 'No',
                    'v2v_feasible': 'Yes' if v2v_feas['possible'] else 'No',
                    'v2i_feasible': 'Yes' if v2i_feas['possible'] else 'No',
                    'selected_rsu_id': selected_rsu_id
                }
                self.task_details.append(task_detail)
        
        if results['total_tasks'] > 0:
            results['success_rate'] = results['successful_tasks'] / results['total_tasks'] * 100
            results['avg_energy_per_task'] = results['total_energy'] / results['total_tasks']
            results['avg_cost_per_task'] = results['total_cost'] / results['total_tasks']
            results['avg_delay_per_task'] = results['total_delay'] / results['total_tasks']
            results['avg_offloading_time_per_task'] = results['total_offloading_time'] / results['total_tasks']
            results['avg_execution_time_per_task'] = results['total_execution_time'] / results['total_tasks']

        # Calculate V2I metrics
        if v2i_requests > 0:
            results['num_links_to_rsu'] = v2i_requests
            results['num_links_successfully_established'] = v2i_success
            results['num_links_failed'] = v2i_failed
            results['avg_time_taken_to_offload_to_rsu'] = sum(v2i_offload_times) / len(v2i_offload_times) if v2i_offload_times else 0
            results['avg_time_taken_to_downlink_data_from_rsu'] = sum(v2i_downlink_times) / len(v2i_downlink_times) if v2i_downlink_times else 0
            results['avg_time_taken_to_execute_task'] = sum(v2i_exec_times) / len(v2i_exec_times) if v2i_exec_times else 0
        else:
            results['num_links_to_rsu'] = 0
            results['num_links_successfully_established'] = 0
            results['num_links_failed'] = 0
            results['avg_time_taken_to_offload_to_rsu'] = 0
            results['avg_time_taken_to_downlink_data_from_rsu'] = 0
            results['avg_time_taken_to_execute_task'] = 0

        self.results = results

        # Add RSU metrics
        self.results['total_rsus'] = len(self.rsus)
        return results

    def generate_excel_report(self):
        """Generate comprehensive Excel report"""
        print("\nGenerating Excel Report...")
        
        wb = openpyxl.Workbook()
        
        # Performance Summary
        ws_perf = wb.active
        ws_perf.title = "Performance_Summary"
        perf_headers = ["Metric", "Value"]
        for col, header in enumerate(perf_headers, 1):
            cell = ws_perf.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
        
        # Calculate additional metrics for Excel report
        failure_rate = 100 - self.results['success_rate']
        total_rsus = len(self.rsus)
        available_rsus = sum(1 for rsu in self.rsus if rsu['current_load'] < rsu['capacity'] * 0.9)

        perf_data = [
            ("Total Tasks", self.results['total_tasks']),
            ("Successful Tasks", self.results['successful_tasks']),
            ("Success Rate (%)", f"{self.results['success_rate']:.2f}"),
            ("Failure Rate (%)", f"{failure_rate:.2f}"),
            ("Average Latency per Task (s)", f"{self.results['avg_delay_per_task']:.4f}"),
            ("Average Energy per Task (J)", f"{self.results['avg_energy_per_task']:.6f}"),
            ("Average Cost per Task ($)", f"{self.results['avg_cost_per_task']:.4f}"),
            ("Total Number of RSUs", total_rsus),
            ("Number of RSUs Available", available_rsus),
            ("Number of links to RSU requested by each vehicle", self.results['num_links_to_rsu']),
            ("Number of links successfully established by each vehicle", self.results["num_links_successfully_established"]),
            ("Number of links failed by each vehicle", self.results["num_links_failed"]),
            ("Average time taken to offload to RSU (s)", self.results["avg_time_taken_to_offload_to_rsu"]),
            ("Average time taken to downlink data from RSU (s)", self.results["avg_time_taken_to_downlink_data_from_rsu"]),
            ("Average time taken to execute task (s)", self.results["avg_time_taken_to_execute_task"])
        ]
        
        for row, (metric, value) in enumerate(perf_data, 2):
            ws_perf.cell(row=row, column=1, value=metric)
            ws_perf.cell(row=row, column=2, value=value)
        
        ws_perf.column_dimensions['A'].width = 40
        ws_perf.column_dimensions['B'].width = 20
        
        # Task Players Sheet
        ws_tasks = wb.create_sheet("Task_Players")
        
        task_headers = [
            "task_id", "vehicle_id", "player_type", "competition_level", "selfishness", 
            "risk_tolerance", "priority", "data_size_mb", "cpu_cycles", "max_delay", 
            "value", "urgency", "decision_made", "agent_behavior", "success", "utility",
            "energy_consumed", "cost", "actual_delay", "local_feasible", "v2v_feasible", "v2i_feasible"
        ]
        
        for col, header in enumerate(task_headers, 1):
            cell = ws_tasks.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
        
        behavior_colors = {
            'selfish': 'FFCCCC',
            'competitive': 'FFE699',
            'opportunistic': 'F4B084',
            'mixed': 'F2F2F2'
        }
        
        row = 2
        # Filter tasks for vehicles 0 to 29
        filtered_tasks = [t for t in self.task_details if 0 <= t['vehicle_id'] <= 29]
        # Sort filtered tasks by priority (descending) for better organization
        sorted_tasks = sorted(filtered_tasks, key=lambda x: x['priority'], reverse=True)
        for task_detail in sorted_tasks:
            ws_tasks.cell(row=row, column=1, value=task_detail['task_id'])
            ws_tasks.cell(row=row, column=2, value=task_detail['vehicle_id'])
            ws_tasks.cell(row=row, column=3, value=task_detail['player_type'])
            ws_tasks.cell(row=row, column=4, value=f"{task_detail['competition_level']:.3f}")
            ws_tasks.cell(row=row, column=5, value=f"{task_detail['selfishness']:.3f}")
            ws_tasks.cell(row=row, column=6, value=f"{task_detail['risk_tolerance']:.3f}")
            ws_tasks.cell(row=row, column=7, value=task_detail['priority'])
            ws_tasks.cell(row=row, column=8, value=f"{task_detail['data_size']/1e6:.2f}")
            ws_tasks.cell(row=row, column=9, value=f"{task_detail['cpu_cycles']:.2e}")
            ws_tasks.cell(row=row, column=10, value=f"{task_detail['max_delay']:.3f}")
            ws_tasks.cell(row=row, column=11, value=f"{task_detail['value']:.2f}")
            ws_tasks.cell(row=row, column=12, value=f"{task_detail['urgency']:.3f}")
            ws_tasks.cell(row=row, column=13, value=task_detail['decision'])
            
            behavior_cell = ws_tasks.cell(row=row, column=14, value=task_detail['agent_behavior'])
            if task_detail['agent_behavior'] in behavior_colors:
                behavior_cell.fill = PatternFill(
                    start_color=behavior_colors[task_detail['agent_behavior']],
                    end_color=behavior_colors[task_detail['agent_behavior']],
                    fill_type="solid"
                )
            
            ws_tasks.cell(row=row, column=15, value='Yes' if task_detail['success'] else 'No')
            ws_tasks.cell(row=row, column=16, value=f"{task_detail['utility']:.4f}")
            ws_tasks.cell(row=row, column=17, value=f"{task_detail['energy']:.6f}")
            ws_tasks.cell(row=row, column=18, value=f"{task_detail['cost']:.4f}")
            ws_tasks.cell(row=row, column=19, value=f"{task_detail['delay']:.4f}")
            ws_tasks.cell(row=row, column=20, value=task_detail['local_feasible'])
            ws_tasks.cell(row=row, column=21, value=task_detail['v2v_feasible'])
            ws_tasks.cell(row=row, column=22, value=task_detail['v2i_feasible'])
            row += 1
        
        for col in range(1, len(task_headers) + 1):
            ws_tasks.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 15
        
        # Vehicle Resources Sheet
        ws_vehicles = wb.create_sheet("Vehicle_Resources")
        
        vehicle_headers = [
            "vehicle_id", "position", "capacity_GHz", "battery_level", "transmission_power",
            "avg_player_type", "avg_competition", "avg_selfishness", "avg_risk",
            "aggressive_tasks", "moderate_tasks", "conservative_tasks",
            "total_tasks", "tasks_completed", "success_rate"
        ]
        
        for col, header in enumerate(vehicle_headers, 1):
            cell = ws_vehicles.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)
        
        for row, vehicle in enumerate(self.vehicles, 2):
            ws_vehicles.cell(row=row, column=1, value=vehicle['id'])
            ws_vehicles.cell(row=row, column=2, value=f"{vehicle['position']:.1f}")
            ws_vehicles.cell(row=row, column=3, value=f"{vehicle['capacity']/1e9:.2f}")
            ws_vehicles.cell(row=row, column=4, value=f"{vehicle['battery_level']:.1f}")
            ws_vehicles.cell(row=row, column=5, value=f"{vehicle['transmission_power']:.1f}")
            ws_vehicles.cell(row=row, column=6, value=vehicle['avg_player_type'])
            ws_vehicles.cell(row=row, column=7, value=f"{vehicle['avg_competition_level']:.3f}")
            ws_vehicles.cell(row=row, column=8, value=f"{vehicle['avg_selfishness']:.3f}")
            ws_vehicles.cell(row=row, column=9, value=f"{vehicle['avg_risk_tolerance']:.3f}")
            ws_vehicles.cell(row=row, column=10, value=vehicle['task_type_distribution']['aggressive'])
            ws_vehicles.cell(row=row, column=11, value=vehicle['task_type_distribution']['moderate'])
            ws_vehicles.cell(row=row, column=12, value=vehicle['task_type_distribution']['conservative'])
            total = vehicle['tasks_assigned']
            ws_vehicles.cell(row=row, column=13, value=total)
            ws_vehicles.cell(row=row, column=14, value=vehicle['tasks_completed'])
            success_rate = (vehicle['tasks_completed']/total*100) if total > 0 else 0
            ws_vehicles.cell(row=row, column=15, value=f"{success_rate:.1f}%")
        
        for col in range(1, len(vehicle_headers) + 1):
            ws_vehicles.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 15
        
        # Decision Distribution Sheet
        ws_decisions = wb.create_sheet("Decision_Distribution")
        ws_decisions.cell(row=1, column=1, value="Decision Type").font = Font(bold=True)
        ws_decisions.cell(row=1, column=2, value="Count").font = Font(bold=True)
        ws_decisions.cell(row=1, column=3, value="Percentage").font = Font(bold=True)
        
        total_decisions = sum(self.decision_counts.values())
        for row, (decision, count) in enumerate(self.decision_counts.items(), 2):
            percentage = (count / total_decisions * 100) if total_decisions > 0 else 0
            ws_decisions.cell(row=row, column=1, value=decision)
            ws_decisions.cell(row=row, column=2, value=count)
            ws_decisions.cell(row=row, column=3, value=f"{percentage:.1f}%")
        
        # Behavior Distribution Sheet
        ws_behaviors = wb.create_sheet("Behavior_Distribution")
        ws_behaviors.cell(row=1, column=1, value="Agent Behavior").font = Font(bold=True)
        ws_behaviors.cell(row=1, column=2, value="Count").font = Font(bold=True)
        ws_behaviors.cell(row=1, column=3, value="Percentage").font = Font(bold=True)
        
        total_behaviors = sum(self.behavior_counts.values())
        for row, (behavior, count) in enumerate(self.behavior_counts.items(), 2):
            percentage = (count / total_behaviors * 100) if total_behaviors > 0 else 0
            cell = ws_behaviors.cell(row=row, column=1, value=behavior)
            if behavior in behavior_colors:
                cell.fill = PatternFill(
                    start_color=behavior_colors[behavior],
                    end_color=behavior_colors[behavior],
                    fill_type="solid"
                )
            ws_behaviors.cell(row=row, column=2, value=count)
            ws_behaviors.cell(row=row, column=3, value=f"{percentage:.1f}%")
        
        # Behavior Legend Sheet
        ws_legend = wb.create_sheet("Behavior_Legend")
        ws_legend.cell(row=1, column=1, value="Agent Behavior").font = Font(bold=True)
        ws_legend.cell(row=1, column=2, value="Description").font = Font(bold=True)
        
        behaviors = [
            ("selfish", "Chose local when better options existed, avoided sharing resources"),
            ("competitive", "Competed for V2V resources with many neighbors"),
            ("opportunistic", "Used expensive V2I when cheaper options existed"),
            ("mixed", "Cannot clearly classify behavior")
        ]
        
        for i, (behavior, description) in enumerate(behaviors, 2):
            cell = ws_legend.cell(row=i, column=1, value=behavior)
            if behavior in behavior_colors:
                cell.fill = PatternFill(
                    start_color=behavior_colors[behavior],
                    end_color=behavior_colors[behavior],
                    fill_type="solid"
                )
            ws_legend.cell(row=i, column=2, value=description)
        
        ws_legend.column_dimensions['A'].width = 20
        ws_legend.column_dimensions['B'].width = 60
        
        # RSU Details Sheet
        ws_rsus = wb.create_sheet("RSU_Details")
        rsu_headers = ["rsu_id", "position", "capacity_GHz", "current_load_GHz", 
                 "load_percentage", "pricing_strategy", "failure_rate"]
        
        for col, header in enumerate(rsu_headers, 1):
            cell = ws_rsus.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="FFC000", end_color="FFC000", fill_type="solid")
        
        for row, rsu in enumerate(self.rsus, 2):
            ws_rsus.cell(row=row, column=1, value=rsu['id'])
            ws_rsus.cell(row=row, column=2, value=f"{rsu['position']:.1f}")
            ws_rsus.cell(row=row, column=3, value=f"{rsu['capacity']/1e9:.2f}")
            ws_rsus.cell(row=row, column=4, value=f"{rsu['current_load']/1e9:.2f}")
            load_pct = (rsu['current_load']/rsu['capacity']*100) if rsu['capacity'] > 0 else 0
            ws_rsus.cell(row=row, column=5, value=f"{load_pct:.1f}%")
            ws_rsus.cell(row=row, column=6, value=rsu['pricing_strategy'])
            ws_rsus.cell(row=row, column=7, value=f"{rsu['failure_rate']*100:.1f}%")
        
        for col in range(1, len(rsu_headers) + 1):
            ws_rsus.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 18

        # Task IDs per Vehicle Sheet
        ws_task_ids = wb.create_sheet("Task_IDs_per_Vehicle")
        task_id_headers = ["Vehicle ID", "Task ID"]
        for col, header in enumerate(task_id_headers, 1):
            cell = ws_task_ids.cell(row=1, column=col, value=header)
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="92D050", end_color="92D050", fill_type="solid")
            cell.font = Font(color="FFFFFF", bold=True)

        row = 2
        for vehicle in self.vehicles:
            for task in vehicle['tasks']:
                ws_task_ids.cell(row=row, column=1, value=vehicle['id'])
                ws_task_ids.cell(row=row, column=2, value=task['id'])
                row += 1

        ws_task_ids.column_dimensions['A'].width = 15
        ws_task_ids.column_dimensions['B'].width = 20

        filename = f"task_based_player_MA_DRL_NOMA_VEC_results_{int(time.time())}.xlsx"
        wb.save(filename)
        print(f"Excel report saved: {filename}")

    def print_summary(self):
        """Print simulation summary"""
        print("\n" + "="*70)
        print("SIMULATION RESULTS SUMMARY")
        print("="*70)
        print(f"Total Tasks Processed: {self.results['total_tasks']}")
        print(f"Successful Tasks: {self.results['successful_tasks']}")
        print(f"Success Rate: {self.results['success_rate']:.2f}%")
        print(f"Failure Rate: {100 - self.results['success_rate']:.2f}%")
        print(f"Average Latency per Task: {self.results['avg_delay_per_task']:.4f} s")
        print(f"Average Energy per Task: {self.results['avg_energy_per_task']:.6f} J")
        print(f"Average Cost per Task: ${self.results['avg_cost_per_task']:.4f}")

        # RSU metrics
        total_rsus = len(self.rsus)
        available_rsus = sum(1 for rsu in self.rsus if rsu['current_load'] < rsu['capacity'] * 0.9)
        print(f"Total Number of RSUs: {total_rsus}")
        print(f"Number of RSUs Available: {available_rsus}")

        print("\nDECISION DISTRIBUTION:")
        total = sum(self.decision_counts.values())
        for decision, count in self.decision_counts.items():
            pct = (count/total*100) if total > 0 else 0
            print(f"  {decision.upper()}: {count} ({pct:.1f}%)")

        print("\nAGENT BEHAVIOR DISTRIBUTION:")
        total = sum(self.behavior_counts.values())
        for behavior, count in sorted(self.behavior_counts.items(), key=lambda x: x[1], reverse=True):
            pct = (count/total*100) if total > 0 else 0
            print(f"  {behavior}: {count} ({pct:.1f}%)")

        print("\nVEHICLE PLAYER TYPE DISTRIBUTION:")
        type_dist = {'aggressive': [], 'moderate': [], 'conservative': []}
        for v in self.vehicles:
            type_dist[v['avg_player_type']].append(v['id'])
        for ptype, vehicle_ids in type_dist.items():
            count = len(vehicle_ids)
            pct = (count/len(self.vehicles)*100)
            ids_str = ', '.join(map(str, sorted(vehicle_ids)))
            print(f"  {ptype.capitalize()}: {count} vehicles ({pct:.1f}%) - IDs: {ids_str}")

        print("\nTASK PRIORITY DISTRIBUTION:")
        priority_dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for task_detail in self.task_details:
            priority = task_detail['priority']
            priority_dist[priority] += 1
        total_tasks = sum(priority_dist.values())
        for priority, count in sorted(priority_dist.items()):
            pct = (count/total_tasks*100) if total_tasks > 0 else 0
            print(f"  Priority {priority}: {count} tasks ({pct:.1f}%)")

    def run_complete_simulation(self):
        """Run complete simulation pipeline"""
        self.initialize_optimized_simulation()
        results = self.run_simulation()
        self.print_summary()
        self.generate_excel_report()
        
        print("\n" + "="*70)
        print("SIMULATION COMPLETED SUCCESSFULLY")
        print("="*70)
        return results


if __name__ == "__main__":
    sim = OptimizedMADRLNOMAVEC()
    results = sim.run_complete_simulation()