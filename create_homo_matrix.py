import numpy as np

class homologousMatrix:
    def __init__(self, resolution, desiredWidth, desiredHeight):
        self.homoMatrix = None
        self.FOVX = 65
        self.FOVY = 39.43 # in degrees

        self.desiredRes = resolution
        self.desiredWidth = desiredWidth
        self.desiredHeight = desiredHeight

        self.bMatrix = self.create_b_matrix()

    def create_k_matrix(self, width, height):
        fovX = np.deg2rad(self.FOVX)
        fovy = np.deg2rad(self.FOVY)

        Fx = (width / 2) / np.tan(fovX / 2)
        Fy = (height / 2) / np.tan(fovy / 2)

        Cx = width / 2
        Cy = height / 2

        return np.array([[Fx, 0, Cx],
                        [0, Fy, Cy],
                        [0, 0, 1]])

    def create_r_matrix(self, beamngData):
        roll = -beamngData.carRot[0] # Negating, and flipping x and y matrixes so that I can match Beamng's weird coordinate system that is not the traditional right handed coordinate system.
        pitch = beamngData.carRot[1]
        yaw = beamngData.carRot[2]
        
        r_y = np.array([[1, 0, 0],
                        [0, np.cos(roll), -np.sin(roll)],
                        [0, np.sin(roll), np.cos(roll)]])

        r_x = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                        [0, 1, 0],
                        [-np.sin(pitch), 0, np.cos(pitch)]])

        r_z = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                        [np.sin(yaw), np.cos(yaw), 0],
                        [0, 0, 1]])

        return r_z @ r_y @ r_x

    def create_b_matrix(self):
        b = np.array([[(1 / self.desiredRes), 0 , self.desiredWidth / 2],
                      [0, (1 / self.desiredRes), self.desiredHeight],
                      [0, 0, 1]])

        return b

    def create_t_vector(self, beamngData, R):
        return -(R @ beamngData.camPos)

    def create_homo_matrix(self, beamngData, imageWidth, imageHeight):     
        k = self.create_k_matrix(imageWidth, imageHeight)
        R = self.create_r_matrix(beamngData)
        t = self.create_t_vector(beamngData, R)

        innerRotationMatrix = np.column_stack((R[:, 0], R[:, 1], t))

        return self.bMatrix @ np.linalg.inv(k @ innerRotationMatrix)