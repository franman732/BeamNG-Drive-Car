import numpy as np

class Matrixes:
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
        self.mountRotation = self.create_mount_rotation()

    def create_k_matrix(self, width, height):
        fovy = np.deg2rad(self.FOVY)

        Fy = (height / 2) / np.tan(fovy / 2)
        Fx = Fy

        Cx = width / 2
        Cy = height / 2

        return np.array([[Fx, 0, Cx],
                        [0, Fy, Cy],
                        [0, 0, 1]], dtype=np.float64)

    def create_mount_rotation(self):
        theta = np.deg2rad(self.cameraPitch)

        forward = np.array([
            0,
            -np.cos(theta),
            -np.sin(theta)
        ])

        right = np.array([
            -1, 0, 0
        ])

        down = np.cross(forward, right)

        M = np.vstack((
            right,
            down,
            forward
        ))

        return M

    def create_r_matrix(self, beamngData):
        M = self.mountRotation

        Q = beamngData.Q
        G = beamngData.G

        R = M @ Q.T @ G

        return R

    def create_b_matrix(self):
        b = np.array([[-self.desiredRes, 0 , self.desiredWidth / 2],
                      [0, self.desiredRes, self.desiredHeight - 1],
                      [0, 0, 1]], dtype=np.float64)

        return b

    def create_t_vector(self, beamngData, R):
        G = beamngData.G

        groundOrigin = np.array([
            beamngData.carPos[0],
            beamngData.carPos[1],
            self.groundZ
        ])
        
        C = G.T @ (
            beamngData.camWorldPos - groundOrigin
        )

        if C[2] <= 0:
            raise ValueError(
                "Camera must be above road plane!"
            )

        return -(R @ C)

    def create_homo_matrix(self, beamngData, imageWidth, imageHeight):     
        K = self.create_k_matrix(imageWidth, imageHeight)
        R = self.create_r_matrix(beamngData)
        t = self.create_t_vector(beamngData, R)

        A = np.column_stack((
            R[:, 0],
            R[:, 1],
            t
        ))

        groundToImage = K @ A

        imageToGround = np.linalg.inv(
            groundToImage
        )

        self.homoMatrix = (
            self.bMatrix @ imageToGround
        )

        return self.homoMatrix 