import subprocess
import numpy as np
from time import time
import pdb
import matplotlib.pyplot as plt
from pathlib import Path

script_dir = Path(__file__).resolve().parent


class CallNeQuick2:
    def __init__(
        self,
        lat: float,
        lon: float,
        hs_1: float,
        hs_2: float,
        year: int,
        month: int,
        ut: float,
        flx: float = 100,
        use_param: str = "y",
        param: str = "F",
        along_ray: str = "y",
    ) -> None:
        self.lat = lat
        self.lon = lon
        self.hs_1 = hs_1
        self.hs_2 = hs_2
        self.year = year
        self.month = month
        self.ut = ut
        self.flx = flx
        self.use_param = use_param
        self.param = param
        self.along_ray = along_ray

        self.__get_Ne__()

    def evalh(self, h: float) -> float:
        """Interpolate electron sendity value at a given height

        Args:
            h (float): Height at which to evaluate the electron density[m]

        Returns:
            float: Ne at h [e/m3]
        """
        return np.interp(h, self.z_prof, self.Neh)

    def __get_Ne__(self):

        ############## input ###################

        # hs_1 - initial altitude in km
        # hs_2 - final altitude in km
        # lat - deg, assuming lat_i = lat_f
        # lon - deg, assuming lon_i = lon_f
        # mth - month
        # flx - F10.7
        # ut - Time UT
        # yr - year
        # use_param - input user parameter 'y' or not 'n'
        # param - 'F' for F10.7 or 'R' for R12
        # along_ray - list electron density profile along ray 'y' or not 'n'

        ############## output ##################

        # Ne - electron density (e/m3)
        # h - altitude (km)

        input_list = [
            self.lat,
            self.lon,
            self.hs_1,
            self.lat,
            self.lon,
            self.hs_2,
            self.year,
            self.month,
            self.ut,
            self.use_param,
            self.param,
            self.flx,
            self.along_ray,
        ]
        slQu2_input = "".join(str(item) + "\n" for item in input_list)
        try:
            result = subprocess.run(
                ["./slQu2"], input=slQu2_input, capture_output=True, check=True, text=True, cwd=script_dir
            )
        except subprocess.CalledProcessError as e:
            print("--- STDERR ---")
            print(e.stderr)  # This will show the exact reason `./slQu2` failed
            print("--- STDOUT ---")
            print(e.stdout)
            raise
        val_Ne = []
        val_h = []
        results_file = script_dir.joinpath("slQu.dat")
        with open(results_file, "r") as f:
            for line in f:
                values = line.split()

                if len(values) == 5:
                    try:
                        val_Ne.append(float(values[4]))
                        val_h.append(float(values[1]))
                    except ValueError:
                        pass
        results_file.unlink()

        self.Neh = np.array(val_Ne)
        self.z_prof = np.array(val_h) * 1000
