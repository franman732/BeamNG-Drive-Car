import numpy as np

class homologousMatrix:
    def __init__(self, resolution, desiredWidth, desiredHeight,
                cameraPitch=0, groundZ=0):
        self.homoMatrix = None
        self.FOVY = 65 # in degrees

        self.cameraPitch = cameraPitch
        self.groundZ = groundZ

        self.desiredRes = resolution
        self.desiredWidth = desiredWidth
        self.desiredHeight = desiredHeight

        self.bMatrix = self.create_b_matrix()

    def create_k_matrix(self, width, height):
        fovy = np.deg2rad(self.FOVY)

        Fy = (height / 2) / np.tan(fovy / 2)
        Fx = Fy

        Cx = width / 2
        Cy = height / 2

        return np.array([[Fx, 0, Cx],
                        [0, Fy, Cy],
                        [0, 0, 1]], dtype=np.float64)

    def create_r_matrix(self, beamngData):
        roll = -beamngData.carRot[0] # Negating, and flipping x and y matrixes so that I can match Beamng's weird coordinate system that is not the traditional right handed coordinate system.
        pitch = beamngData.carRot[1]
        yaw = beamngData.carRot[2]
        
        r_x = np.array([[1, 0, 0],
                        [0, np.cos(roll), -np.sin(roll)],
                        [0, np.sin(roll), np.cos(roll)]])

        r_y = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                        [0, 1, 0],
                        [-np.sin(pitch), 0, np.cos(pitch)]])

        r_z = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                        [np.sin(yaw), np.cos(yaw), 0],
                        [0, 0, 1]])

        return r_z @ r_y @ r_x

    def create_b_matrix(self):
        b = np.array([[-self.desiredRes, 0 , self.desiredWidth / 2],
                      [0, self.desiredRes, self.desiredHeight - 1],
                      [0, 0, 1]], dtype=np.float64)

        return b

    def create_t_vector(self, beamngData, R):
        c = beamngData.camPos.copy()
        c[2] -= self.groundZ
        
        return -(R @ c)

    def create_homo_matrix(self, beamngData, imageWidth, imageHeight):     
        k = self.create_k_matrix(imageWidth, imageHeight)
        R = self.create_r_matrix(beamngData)
        t = self.create_t_vector(beamngData, R)

        innerRotationMatrix = np.column_stack((R[:, 0], R[:, 1], t))

        return self.bMatrix @ np.linalg.inv(k @ innerRotationMatrix)