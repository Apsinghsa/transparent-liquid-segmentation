"""Enumerate adapters with the same DXGI indices DirectML uses."""

import ctypes
import sys
from dataclasses import dataclass
from uuid import UUID


NVIDIA_VENDOR_ID = 0x10DE
DXGI_ERROR_NOT_FOUND = 0x887A0002
DXGI_ADAPTER_FLAG_SOFTWARE = 2


@dataclass(frozen=True)
class Adapter:
    index: int
    name: str
    vendor_id: int
    dedicated_video_memory: int
    luid: tuple[int, int]


class AdapterDescription(ctypes.Structure):
    # DXGI_ADAPTER_DESC1. LUID consists of a DWORD and a LONG.
    _fields_ = [
        ("description", ctypes.c_wchar * 128),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("subsystem_id", ctypes.c_uint32),
        ("revision", ctypes.c_uint32),
        ("dedicated_video_memory", ctypes.c_size_t),
        ("dedicated_system_memory", ctypes.c_size_t),
        ("shared_system_memory", ctypes.c_size_t),
        ("luid_low", ctypes.c_uint32),
        ("luid_high", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


def _method(instance, slot, result, *arguments):
    vtable = ctypes.cast(instance, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *arguments)(vtable[slot])


def _check_hresult(result):
    if result < 0:
        raise OSError(f"DXGI returned 0x{result & 0xFFFFFFFF:08X}")


def windows_adapters():
    if sys.platform != "win32":
        return []

    dxgi = ctypes.WinDLL("dxgi.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    create_factory = dxgi.CreateDXGIFactory2
    create_factory.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    create_factory.restype = ctypes.c_int32
    factory_id = (ctypes.c_ubyte * 16).from_buffer_copy(
        UUID("1bc6ea02-ef36-464f-bf0c-21ca39e5168a").bytes_le  # IID_IDXGIFactory4
    )
    factory = ctypes.c_void_p()
    _check_hresult(create_factory(0, factory_id, ctypes.byref(factory)))

    adapters = []
    try:
        # IDXGIFactory1::EnumAdapters1 is slot 12 in IDXGIFactory4.
        enumerate_adapter = _method(factory, 12, ctypes.c_int32, ctypes.c_uint32,
                                    ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            result = enumerate_adapter(factory, index, ctypes.byref(adapter))
            if result & 0xFFFFFFFF == DXGI_ERROR_NOT_FOUND:
                return adapters
            _check_hresult(result)
            try:
                # IDXGIAdapter1::GetDesc1 is slot 10.
                describe = _method(adapter, 10, ctypes.c_int32, ctypes.POINTER(AdapterDescription))
                description = AdapterDescription()
                _check_hresult(describe(adapter, ctypes.byref(description)))
                if not description.flags & DXGI_ADAPTER_FLAG_SOFTWARE:
                    adapters.append(Adapter(index, description.description, description.vendor_id,
                                            description.dedicated_video_memory,
                                            (description.luid_low, description.luid_high)))
            finally:
                _method(adapter, 2, ctypes.c_uint32)(adapter)  # IUnknown::Release
            index += 1
    finally:
        _method(factory, 2, ctypes.c_uint32)(factory)
