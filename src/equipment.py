"""Equipment catalog, sensor baselines, failure modes, and maintenance recommendations."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class SensorBaseline:
    temperature_c: float
    vibration_mms: float
    pressure_bar: float
    rpm: float
    power_kw: float
    acoustic_db: float


@dataclass(frozen=True)
class EquipmentSpec:
    equipment_id: str
    name: str
    equipment_type: str
    location: str
    baseline: SensorBaseline
    max_safe_temp_c: float
    max_safe_vibration_mms: float
    min_safe_pressure_bar: float


EQUIPMENT_CATALOG: Dict[str, EquipmentSpec] = {
    "CNC-MILL-01": EquipmentSpec(
        equipment_id="CNC-MILL-01",
        name="5-Axis CNC Milling Center",
        equipment_type="CNC Milling Machine",
        location="Bay A - Machining Line 1",
        baseline=SensorBaseline(
            temperature_c=58.0,
            vibration_mms=1.8,
            pressure_bar=6.5,
            rpm=4200.0,
            power_kw=24.5,
            acoustic_db=72.0,
        ),
        max_safe_temp_c=82.0,
        max_safe_vibration_mms=5.2,
        min_safe_pressure_bar=4.8,
    ),
    "HYD-PRESS-02": EquipmentSpec(
        equipment_id="HYD-PRESS-02",
        name="250-Ton Hydraulic Press",
        equipment_type="Hydraulic Press",
        location="Bay B - Forming Line 2",
        baseline=SensorBaseline(
            temperature_c=52.0,
            vibration_mms=1.4,
            pressure_bar=185.0,
            rpm=1450.0,
            power_kw=42.0,
            acoustic_db=76.0,
        ),
        max_safe_temp_c=76.0,
        max_safe_vibration_mms=4.5,
        min_safe_pressure_bar=145.0,
    ),
    "CENT-PUMP-03": EquipmentSpec(
        equipment_id="CENT-PUMP-03",
        name="High-Flow Centrifugal Pump",
        equipment_type="Centrifugal Pump",
        location="Utilities - Cooling Loop A",
        baseline=SensorBaseline(
            temperature_c=46.0,
            vibration_mms=2.1,
            pressure_bar=12.4,
            rpm=2950.0,
            power_kw=18.0,
            acoustic_db=69.0,
        ),
        max_safe_temp_c=72.0,
        max_safe_vibration_mms=5.8,
        min_safe_pressure_bar=8.5,
    ),
    "IND-COMP-04": EquipmentSpec(
        equipment_id="IND-COMP-04",
        name="Rotary Screw Air Compressor",
        equipment_type="Industrial Compressor",
        location="Utilities - Plant Air Station",
        baseline=SensorBaseline(
            temperature_c=68.0,
            vibration_mms=2.3,
            pressure_bar=9.2,
            rpm=3550.0,
            power_kw=55.0,
            acoustic_db=81.0,
        ),
        max_safe_temp_c=95.0,
        max_safe_vibration_mms=6.0,
        min_safe_pressure_bar=6.8,
    ),
    "GAS-TURB-05": EquipmentSpec(
        equipment_id="GAS-TURB-05",
        name="Auxiliary Gas Turbine Generator",
        equipment_type="Gas Turbine",
        location="Powerhouse - Unit 5",
        baseline=SensorBaseline(
            temperature_c=78.0,
            vibration_mms=2.6,
            pressure_bar=16.5,
            rpm=8500.0,
            power_kw=120.0,
            acoustic_db=86.0,
        ),
        max_safe_temp_c=108.0,
        max_safe_vibration_mms=6.8,
        min_safe_pressure_bar=12.0,
    ),
}

FAILURE_MODES: List[str] = [
    "normal",
    "bearing_wear",
    "thermal_overload",
    "seal_leak",
    "cavitation",
]

MAINTENANCE_PLAYBOOK: Dict[str, Dict[str, object]] = {
    "bearing_wear": {
        "title": "Inspect & Replace Spindle / Rotor Bearings",
        "actions": [
            "Schedule immediate vibration spectrum analysis and bearing clearance check.",
            "Inspect lubrication line flow and check grease/oil for metallic debris.",
            "Prepare replacement bearing kit and perform laser shaft alignment post-swap.",
        ],
        "parts": ["Precision Bearing Assembly", "High-Temp Synthetic Lubricant", "Shaft Seal Kit"],
        "estimated_downtime_saved_hours": 18.0,
    },
    "thermal_overload": {
        "title": "Coolant Circuit & Thermal Management Service",
        "actions": [
            "Inspect heat exchanger fins, coolant pump flow rate, and thermal relief valves.",
            "Clean clogged air/oil filters and verify cooling fan amperage.",
            "Reduce peak load by 15% until operating temperature stabilizes below nominal.",
        ],
        "parts": ["Coolant Filter Cartridge", "Thermal Sensor Probe", "Synthetic Coolant"],
        "estimated_downtime_saved_hours": 14.0,
    },
    "seal_leak": {
        "title": "Hydraulic / Pressure Seal & Gasket Replacement",
        "actions": [
            "Isolate pressure circuit and inspect primary mechanical seals and O-rings.",
            "Check hydraulic/process fluid reservoir level and pressure regulator calibration.",
            "Torque flange bolts to spec and run a 15-minute pressure-hold leak test.",
        ],
        "parts": ["Mechanical Seal Kit", "Viton O-Ring Set", "Hydraulic Fluid"],
        "estimated_downtime_saved_hours": 12.0,
    },
    "cavitation": {
        "title": "Suction Line Inspection & Impeller Check",
        "actions": [
            "Check suction strainer for blockage and verify inlet NPSH margin.",
            "Bleed trapped air/vapor from pump casing and inspect impeller for pitting.",
            "Verify discharge throttle valve position to eliminate flow recirculation.",
        ],
        "parts": ["Suction Strainer Basket", "Impeller Wear Ring", "Gasket Set"],
        "estimated_downtime_saved_hours": 16.0,
    },
    "normal": {
        "title": "Routine Preventive Inspection",
        "actions": [
            "Continue automated telemetry monitoring on standard interval.",
            "Log routine visual inspection during next scheduled shift handover.",
        ],
        "parts": [],
        "estimated_downtime_saved_hours": 0.0,
    },
}
