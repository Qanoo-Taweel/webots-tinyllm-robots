"""
    Araci Python ile kontrol etme ornegi (ArduCopter SITL + pymavlink).

    Once simulasyonu baslatin ("SITL + MAVProxy Baslat" kisayolu), sonra:
        python kontrol.py

    En alttaki "UCUS PLANI" bolumunu degistirerek kendi ucusunuzu yazabilirsiniz.
    Kullanilabilir fonksiyonlar: set_mode, arm, takeoff, goto, land
"""

import math
import time
import pymavlink.mavutil as utility
import pymavlink.dialects.v20.all as dialect

# SITL, betikler icin telemetriyi dogrudan bu porta gonderir (SERIAL1)
vehicle = utility.mavlink_connection(device="udpin:127.0.0.1:14560")
vehicle.wait_heartbeat()
print("Araca baglanildi. Sistem:", vehicle.target_system, "Bilesen:", vehicle.target_component)


def send_command(command, p1=0, p2=0, p3=0, p4=0, p5=0, p6=0, p7=0, timeout=10):
    """COMMAND_LONG gonderir; arac kabul ederse True dondurur"""
    vehicle.mav.command_long_send(vehicle.target_system, vehicle.target_component,
                                  command, 0, p1, p2, p3, p4, p5, p6, p7)
    deadline = time.time() + timeout
    while time.time() < deadline:
        ack = vehicle.recv_match(type="COMMAND_ACK", blocking=True, timeout=1)
        if ack is not None and ack.command == command:
            return ack.result == dialect.MAV_RESULT_ACCEPTED
    return False


def set_mode(mode_name):
    """ucus modunu degistirir (GUIDED, LOITER, RTL, LAND ...)"""
    mode_id = vehicle.mode_mapping()[mode_name]
    if not send_command(dialect.MAV_CMD_DO_SET_MODE,
                        dialect.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode_id):
        raise RuntimeError("Mod degistirilemedi: " + mode_name)
    print("Mod:", mode_name)


def arm(timeout=90):
    """motorlari calistirir; EKF konum bulana kadar reddedilirse yeniden dener"""
    deadline = time.time() + timeout
    while not send_command(dialect.MAV_CMD_COMPONENT_ARM_DISARM, 1):
        if time.time() > deadline:
            raise RuntimeError("Arac arm edilemedi")
        print("Arm reddedildi, yeniden deneniyor...")
        time.sleep(2)
    print("Arac arm edildi")


def takeoff(altitude, timeout=60):
    """GUIDED modda ve arm edilmisken verilen irtifaya (metre) kalkar"""
    if not send_command(dialect.MAV_CMD_NAV_TAKEOFF, p7=altitude):
        raise RuntimeError("Kalkis komutu reddedildi")
    print("Kalkis:", altitude, "m")
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = vehicle.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=2)
        if message is not None and message.relative_alt * 1e-3 >= altitude - 1:
            print("Irtifaya ulasildi:", round(message.relative_alt * 1e-3, 1), "m")
            return
    raise RuntimeError("Kalkis irtifasina ulasilamadi")


def goto(north, east, altitude, timeout=120):
    """kalkis noktasina gore kuzey/dogu (metre) konumuna ve irtifaya (metre) gider"""
    vehicle.mav.set_position_target_local_ned_send(
        0, vehicle.target_system, vehicle.target_component,
        dialect.MAV_FRAME_LOCAL_NED,
        0b110111111000,            # yalnizca konum kullan (hiz, ivme, yaw yok)
        north, east, -altitude,    # NED ekseninde asagi pozitif oldugu icin irtifa eksi
        0, 0, 0, 0, 0, 0, 0, 0)
    print("Hedef: kuzey", north, "m, dogu", east, "m, irtifa", altitude, "m")
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = vehicle.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=2)
        if message is None:
            continue
        distance = math.sqrt((message.x - north) ** 2 + (message.y - east) ** 2
                             + (message.z + altitude) ** 2)
        if distance < 1:
            print("Hedefe ulasildi")
            return
    raise RuntimeError("Hedefe ulasilamadi")


def land(timeout=120):
    """bulundugu yere iner ve motorlar durana kadar bekler"""
    set_mode("LAND")
    deadline = time.time() + timeout
    while time.time() < deadline:
        heartbeat = vehicle.recv_match(type="HEARTBEAT", blocking=True, timeout=2)
        if heartbeat is None:
            continue
        # ayni baglantidan yer istasyonunun (MAVProxy) heartbeat'i de gelir ve o hep
        # "arm degil" der; yalnizca aracin kendi heartbeat'ine bak
        if heartbeat.get_srcSystem() != vehicle.target_system or heartbeat.type == dialect.MAV_TYPE_GCS:
            continue
        if not heartbeat.base_mode & dialect.MAV_MODE_FLAG_SAFETY_ARMED:
            print("Arac indi, motorlar durdu")
            return
    raise RuntimeError("Inis tamamlanamadi")


# ---------------- UCUS PLANI ----------------
if __name__ == "__main__":
    set_mode("GUIDED")
    arm()
    takeoff(10)
    goto(north=20, east=0, altitude=10)    # 20 m kuzeye git
    goto(north=20, east=20, altitude=10)   # 20 m doguya git
    goto(north=0, east=0, altitude=10)     # kalkis noktasinin ustune don
    land()
