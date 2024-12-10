# Import necessary libraries
import matplotlib.pyplot as plt
import pickle
import os
import sys

def show_figure(fig):
    # Use plt.show() in Colab to display the figure
    fig.show()

path = sys.argv[1]  # Argument with path to the file
if os.path.isfile(path):
    if path.split('.')[-1] == 'pickle':  # Check if it's a pickle file
        print("Loading", os.path.basename(path))
        figx = pickle.load(open(path, 'rb'))
        show_figure(figx)

# import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt

# import pickle
# import os
# import sys

# def show_figure(fig):
#     # create a dummy figure and use its
#     # manager to display "fig"
#     dummy = plt.figure(num=1)
#     new_manager = dummy.canvas.manager
#     new_manager.canvas.figure = fig
#     fig.set_canvas(new_manager.canvas)
#     plt.axis('equal')
#     plt.show()

# # plt.switch_backend('TkAgg')

# path = sys.argv[1]
# if os.path.isfile(path):
#     if(path.split('.')[-1] == 'pickle'):
#         print("Loading", path.split('/')[-1])
#         figx = pickle.load(open(path, 'rb'))
#         show_figure(figx)
