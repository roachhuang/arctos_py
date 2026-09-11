"""Python port of arctos_hardware_interface MksServoDriver.

Implements SocketCAN communication for MKS SERVO42/57D_CAN controllers.
"""

from __future__ import annotations

import errno
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence


logger = logging.getLogger(__name__)


class CANCommands:
    QUERY_MOTOR = 0xF1
    READ_ENCODER = 0x31
    READ_VELOCITY = 0x32
    READ_PULSES = 0x33
    READ_IO = 0x34
    READ_RAW_ENCODER = 0x35
    READ_ERROR = 0x39
    READ_ENABLE_STATE = 0x3A
    READ_SHAFT_PROTECTION_STATE = 0x3E
    CALIBRATE = 0x80
    SET_WORKING_MODE = 0x82
    SET_CURRENT = 0x83
    SET_SUBDIVISIONS = 0x84
    SET_ENABLE_SETTINGS = 0x85
    SET_DIRECTION = 0x86
    SET_SHAFT_PROTECTION = 0x88
    SET_HOME_PARAMS = 0x90
    GO_HOME = 0x91
    SET_ZERO_POSITION = 0x92
    SET_HOLDING_CURRENT = 0x9B
    ENABLE_MOTOR = 0xF3
    RELATIVE_POSITION = 0xF4
    ABSOLUTE_POSITION = 0xF5
    SPEED_CONTROL = 0xF6
    EMERGENCY_STOP = 0xF7
    POSITION_CONTROL = 0xFD
    ABSOLUTE_POSITION_PULSE = 0xFE


@dataclass
class CanFrame:
    can_id: int
    data: bytes


class MksServoDriver:
    """Thread-safe SocketCAN driver for MKS servo motors."""

    DEFAULT_CAN_IDS = (1, 2, 3, 4, 5, 6)
    STATUS_PENDING = 0xFF
    SEND_RETRY_DELAYS_S = (0.002, 0.005, 0.01)
    RECOMMENDED_TX_QLEN = 1000
    MIN_TX_QLEN_WARN = 64

    def __init__(self, can_ids: Sequence[int] = DEFAULT_CAN_IDS) -> None:
        self._sock: Optional[socket.socket] = None
        self._running = False
        self._poll_thread: Optional[threading.Thread] = None

        self._tx_lock = threading.Lock()
        self._pos_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._status_lock = threading.Lock()

        ids = tuple(int(can_id) for can_id in can_ids)
        if not ids:
            raise ValueError("At least one CAN ID is required")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate CAN IDs are not allowed: {ids}")
        self._can_ids: tuple[int, ...] = ids
        self._idx_by_can_id = {can_id: idx for idx, can_id in enumerate(self._can_ids)}
        n = len(self._can_ids)

        self._positions: List[int] = [0] * n
        self._position_timestamps: List[float] = [float("-inf")] * n
        self._position_valid: List[bool] = [False] * n
        self._in1_states: List[bool] = [True] * n
        self._in2_states: List[bool] = [True] * n
        self._command_status: List[int] = [0] * n
        self._homing_status: List[int] = [0] * n

    def connect(self, can_interface: str = "can0") -> bool:
        try:
            sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            sock.bind((can_interface,))
            sock.setblocking(False)
            self._set_filters(sock, self._can_ids)
        except OSError:
            return False

        self._warn_low_tx_queue(can_interface)
        self._sock = sock
        self._running = True
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        return True

    @classmethod
    def _warn_low_tx_queue(cls, can_interface: str) -> None:
        txqlen_path = Path("/sys/class/net") / can_interface / "tx_queue_len"
        try:
            txqlen = int(txqlen_path.read_text(encoding="ascii").strip())
        except Exception:
            return
        if txqlen >= cls.MIN_TX_QLEN_WARN:
            return
        logger.warning(
            "SocketCAN %s tx_queue_len=%d is low and may cause ENOBUFS ('No buffer space available'). "
            "Increase it, e.g. `sudo ip link set %s txqueuelen %d`.",
            can_interface,
            txqlen,
            can_interface,
            cls.RECOMMENDED_TX_QLEN,
        )

    def deactive(self) -> None:
        self._running = False
        for can_id in self._can_ids:
            self.send_cmd_sync(can_id, CANCommands.ENABLE_MOTOR, (0x00,), 100)

        if self._poll_thread and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.0)
        self._poll_thread = None

        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def send_cmd(self, can_id: int, code: int, params: Sequence[int] = ()) -> bool:
        if not self._valid_id(can_id) or self._sock is None:
            return False

        data = bytes([code, *params, self.calc_crc(can_id, [code, *params])])
        if len(data) > 8:
            return False

        payload = data.ljust(8, b"\x00")
        frame = struct.pack("=IB3x8s", can_id & 0x7FF, len(data), payload)
        with self._tx_lock:
            attempts = len(self.SEND_RETRY_DELAYS_S) + 1
            for attempt in range(attempts):
                try:
                    return self._sock.send(frame) == len(frame)
                except OSError as exc:
                    if exc.errno != errno.ENOBUFS or attempt >= attempts - 1:
                        return False
                    time.sleep(self.SEND_RETRY_DELAYS_S[attempt])
            return False

    def run_position_abs(self, can_id: int, speed: int, accel: int, position: int) -> bool:
        acc = max(0, min(255, int(accel)))
        params = [
            (int(speed) >> 8) & 0xFF,
            int(speed) & 0xFF,
            acc,
            (int(position) >> 16) & 0xFF,
            (int(position) >> 8) & 0xFF,
            int(position) & 0xFF,
        ]
        return self.send_cmd(can_id, CANCommands.ABSOLUTE_POSITION, params)

    def run_position_abs_sync(
        self, can_id: int, speed: int, accel: int, position: int, timeout_ms: int = 100
    ) -> int:
        params = [
            (int(speed) >> 8) & 0xFF,
            int(speed) & 0xFF,
            int(accel) & 0xFF,
            (int(position) >> 16) & 0xFF,
            (int(position) >> 8) & 0xFF,
            int(position) & 0xFF,
        ]
        return self.send_cmd_sync(can_id, CANCommands.ABSOLUTE_POSITION, params, timeout_ms)

    def query_position(self, can_id: int) -> bool:
        return self.send_cmd(can_id, CANCommands.READ_ENCODER)

    def query_position_sync(self, can_id: int, timeout_ms: int = 100) -> bool:
        if not self._valid_id(can_id):
            return False
        idx = self._idx(can_id)
        with self._pos_lock:
            prev_stamp = self._position_timestamps[idx]
        if not self.query_position(can_id):
            return False
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while time.monotonic() < deadline:
            with self._pos_lock:
                if self._position_valid[idx] and self._position_timestamps[idx] > prev_stamp:
                    return True
            time.sleep(0.001)
        return False

    def is_position_fresh(self, can_id: int, max_age_ms: int = 100) -> bool:
        if not self._valid_id(can_id):
            return False
        now = time.monotonic()
        idx = self._idx(can_id)
        with self._pos_lock:
            if not self._position_valid[idx]:
                return False
            age_s = now - self._position_timestamps[idx]
        return age_s <= (max_age_ms / 1000.0)

    def enable_motor(self, can_id: int, enabled: bool) -> bool:
        return self.send_cmd(can_id, CANCommands.ENABLE_MOTOR, [0x01 if enabled else 0x00])

    def enable_motor_sync(self, can_id: int, enabled: bool, timeout_ms: int = 100) -> int:
        return self.send_cmd_sync(
            can_id, CANCommands.ENABLE_MOTOR, [0x01 if enabled else 0x00], timeout_ms
        )

    def home(self, can_id: int) -> bool:
        return self.send_cmd(can_id, CANCommands.GO_HOME)

    def home_sync(self, can_id: int, timeout_ms: int = 5000) -> int:
        return self.send_cmd_sync(can_id, CANCommands.GO_HOME, (), timeout_ms, use_homing_status=True)

    def set_zero(self, can_id: int) -> bool:
        return self.send_cmd(can_id, CANCommands.SET_ZERO_POSITION)

    def set_zero_sync(self, can_id: int, timeout_ms: int = 100) -> int:
        return self.send_cmd_sync(can_id, CANCommands.SET_ZERO_POSITION, (), timeout_ms)

    def set_holding_current(self, can_id: int, percentage: int) -> bool:
        hold_val = max(0, min(8, (int(percentage) - 10) // 10))
        return self.send_cmd(can_id, CANCommands.SET_HOLDING_CURRENT, [hold_val])

    def emergency_stop(self, can_id: int) -> None:
        self.send_cmd(can_id, CANCommands.EMERGENCY_STOP)

    def query_io(self, can_id: int) -> bool:
        return self.send_cmd(can_id, CANCommands.READ_IO)

    # C++ API compatibility aliases
    def sendCmd(self, can_id: int, code: int, params: Sequence[int] = ()) -> bool:
        return self.send_cmd(can_id, code, params)

    def sendCmdWithStatusSync(
        self, can_id: int, code: int, params: Sequence[int] = (), timeout_ms: int = 150
    ) -> int:
        return self.send_cmd_sync(can_id, code, params, timeout_ms)

    def runPositionAbs(self, can_id: int, speed: int, accel: int, position: int) -> bool:
        return self.run_position_abs(can_id, speed, accel, position)

    def runPositionAbsSync(
        self, can_id: int, speed: int, accel: int, position: int, timeout_ms: int = 100
    ) -> int:
        return self.run_position_abs_sync(can_id, speed, accel, position, timeout_ms)

    def queryPosition(self, can_id: int) -> bool:
        return self.query_position(can_id)

    def queryPositionSync(self, can_id: int, timeout_ms: int = 100) -> bool:
        return self.query_position_sync(can_id, timeout_ms)

    def isPositionFresh(self, can_id: int, max_age_ms: int = 100) -> bool:
        return self.is_position_fresh(can_id, max_age_ms)

    def enableMotor(self, can_id: int, enabled: bool) -> bool:
        return self.enable_motor(can_id, enabled)

    def enableMotorSync(self, can_id: int, enabled: bool, timeout_ms: int = 100) -> int:
        return self.enable_motor_sync(can_id, enabled, timeout_ms)

    def setZero(self, can_id: int) -> bool:
        return self.set_zero(can_id)

    def setZeroSync(self, can_id: int, timeout_ms: int = 100) -> int:
        return self.set_zero_sync(can_id, timeout_ms)

    def setHoldingCurrent(self, can_id: int, percentage: int) -> bool:
        return self.set_holding_current(can_id, percentage)

    def EmergencyStop(self, can_id: int) -> None:
        self.emergency_stop(can_id)

    def queryIO(self, can_id: int) -> bool:
        return self.query_io(can_id)

    def getPositions(self) -> List[int]:
        return self.get_positions()

    def getPosition(self, can_id: int) -> int:
        return self.get_position(can_id)

    def getIN1State(self, can_id: int) -> bool:
        return self.get_in1_state(can_id)

    def getIN2State(self, can_id: int) -> bool:
        return self.get_in2_state(can_id)

    def getIN1States(self) -> List[bool]:
        return self.get_in1_states()

    def getIN2States(self) -> List[bool]:
        return self.get_in2_states()

    def getCommandStatus(self, can_id: int) -> int:
        return self.get_command_status(can_id)

    def getHomingStatus(self, can_id: int) -> int:
        return self.get_homing_status(can_id)

    def get_positions(self) -> List[int]:
        with self._pos_lock:
            return list(self._positions)

    def get_position(self, can_id: int) -> int:
        if not self._valid_id(can_id):
            return 0
        with self._pos_lock:
            return self._positions[self._idx(can_id)]

    def get_in1_state(self, can_id: int) -> bool:
        if not self._valid_id(can_id):
            return False
        with self._io_lock:
            return self._in1_states[self._idx(can_id)]

    def get_in2_state(self, can_id: int) -> bool:
        if not self._valid_id(can_id):
            return False
        with self._io_lock:
            return self._in2_states[self._idx(can_id)]

    def get_in1_states(self) -> List[bool]:
        with self._io_lock:
            return list(self._in1_states)

    def get_in2_states(self) -> List[bool]:
        with self._io_lock:
            return list(self._in2_states)

    def get_command_status(self, can_id: int) -> int:
        if not self._valid_id(can_id):
            return self.STATUS_PENDING
        with self._status_lock:
            return self._command_status[self._idx(can_id)]

    def get_homing_status(self, can_id: int) -> int:
        if not self._valid_id(can_id):
            return self.STATUS_PENDING
        with self._status_lock:
            return self._homing_status[self._idx(can_id)]

    def send_cmd_sync(
        self,
        can_id: int,
        cmd: int,
        params: Sequence[int],
        timeout_ms: int,
        use_homing_status: bool = False,
    ) -> int:
        if not self._valid_id(can_id):
            return self.STATUS_PENDING

        with self._status_lock:
            if use_homing_status:
                self._homing_status[self._idx(can_id)] = self.STATUS_PENDING
            else:
                self._command_status[self._idx(can_id)] = self.STATUS_PENDING

        if not self.send_cmd(can_id, cmd, params):
            return self.STATUS_PENDING

        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while time.monotonic() < deadline:
            with self._status_lock:
                status = (
                    self._homing_status[self._idx(can_id)]
                    if use_homing_status
                    else self._command_status[self._idx(can_id)]
                )
            if status != self.STATUS_PENDING:
                return status
            time.sleep(0.001)
        return self.STATUS_PENDING

    def _poll_loop(self) -> None:
        tick = 0
        tick_s = 0.005
        poll_ticks = 4  # 20ms
        while self._running:
            if tick % poll_ticks == 0:
                for can_id in self._can_ids:
                    self.query_position(can_id)

            for frame in self._read_all_available():
                self._process_can_frame(frame)

            tick += 1
            time.sleep(tick_s)

    def _read_all_available(self) -> List[CanFrame]:
        frames: List[CanFrame] = []
        if self._sock is None:
            return frames

        while True:
            try:
                raw = self._sock.recv(16)
                if len(raw) != 16:
                    break
            except BlockingIOError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                return frames
            except OSError:
                return frames

            can_id, dlc, payload = struct.unpack("=IB3x8s", raw)
            data = payload[:dlc]
            if data:
                frames.append(CanFrame(can_id=can_id & 0x7FF, data=data))
        return frames

    def _process_can_frame(self, frame: CanFrame) -> Optional[int]:
        can_id = frame.can_id & 0x7FF
        if not self._valid_id(can_id) or not frame.data:
            return None

        idx = self._idx(can_id)
        cmd = frame.data[0]

        if cmd == CANCommands.READ_ENCODER and len(frame.data) == 8:
            pos = self.to_i48(frame.data[1:7])
            with self._pos_lock:
                self._positions[idx] = pos
                self._position_timestamps[idx] = time.monotonic()
                self._position_valid[idx] = True
            return pos

        if cmd == CANCommands.READ_IO and len(frame.data) == 3:
            io_status = frame.data[1]
            with self._io_lock:
                self._in1_states[idx] = (io_status & 0x01) == 0
                self._in2_states[idx] = (io_status & 0x02) == 0
            return None

        if cmd in (CANCommands.GO_HOME, CANCommands.CALIBRATE) and len(frame.data) >= 3:
            with self._status_lock:
                self._homing_status[idx] = frame.data[1]
            return None

        if cmd in (
            CANCommands.ABSOLUTE_POSITION,
            CANCommands.ENABLE_MOTOR,
            CANCommands.SET_ZERO_POSITION,
            CANCommands.SET_WORKING_MODE,
            CANCommands.SET_CURRENT,
            CANCommands.SET_SUBDIVISIONS,
            CANCommands.SET_ENABLE_SETTINGS,
            CANCommands.SET_SHAFT_PROTECTION,
            CANCommands.SET_HOLDING_CURRENT,
            0xF2,  # legacy set-holding-current reply code
        ) and len(frame.data) >= 3:
            with self._status_lock:
                self._command_status[idx] = frame.data[1]
            return None

        return None

    @staticmethod
    def calc_crc(can_id: int, data: Sequence[int]) -> int:
        return ((can_id & 0x7FF) + sum(int(x) & 0xFF for x in data)) & 0xFF

    @staticmethod
    def calcCrc(can_id: int, data: Sequence[int]) -> int:
        return MksServoDriver.calc_crc(can_id, data)

    @staticmethod
    def to_i48(payload_6b: bytes) -> int:
        if len(payload_6b) != 6:
            raise ValueError("to_i48 requires exactly 6 bytes")
        raw = int.from_bytes(payload_6b, byteorder="big", signed=False)
        if raw & (1 << 47):
            raw -= 1 << 48
        return raw

    @staticmethod
    def toI48(payload_6b: bytes) -> int:
        return MksServoDriver.to_i48(payload_6b)

    def _valid_id(self, can_id: int) -> bool:
        return int(can_id) in self._idx_by_can_id

    def _idx(self, can_id: int) -> int:
        return self._idx_by_can_id[int(can_id)]

    @staticmethod
    def _set_filters(sock: socket.socket, can_ids: Sequence[int]) -> None:
        # struct can_filter { canid_t can_id; canid_t can_mask; }
        can_sff_mask = 0x7FF
        packed = b"".join(struct.pack("=II", can_id & can_sff_mask, can_sff_mask) for can_id in can_ids)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, packed)
