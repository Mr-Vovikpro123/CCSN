import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation

data = np.load('data_test.npz')

radius = data['radius']
animation_data = data['density_animation']
timeline = data['timeline']

frames = len(timeline)

limit_left = np.where(radius >= 0)[0][0]
#limit_right = np.where(radius >= 2e8)[0][0]
#limit_right = np.where(radius >= 150)[0][0]
limit_right = len(radius)

fig, ax = plt.subplots()
line, = ax.plot(radius[limit_left:limit_right], animation_data[0][limit_left:limit_right], color='tab:blue')
ax.set(xlabel='Radius', ylabel='F(R)')


#if np.min(animation_data) > 0:
#    plt.semilogy()
#    ax.set_ylim(bottom=np.min(animation_data) / 1.5, top=np.max(animation_data) * 1.5)
#    #ax.set_ylim(bottom=10, top=7e5)
#else:
#    ax.set_ylim(bottom=np.min(animation_data), top=np.max(animation_data))

plt.semilogy()
ax.set_ylim(bottom=np.min(animation_data) / 1.5, top=np.max(animation_data) * 1.5)

ax.grid()

title_text = ax.set_title(f't: {int(timeline[0] // 1):02d}:{int(1000 * (timeline[0]%1)):03d}')

def animate(j):
    if j % max(1, frames // 100) == 0:
        print(f"{round(100*j/frames, 2)}%")

    line.set_data(radius[limit_left:limit_right], animation_data[j][limit_left:limit_right])
    title_text.set_text(f't: {int(timeline[j] // 1):02d}:{int(1000 * (timeline[j]%1)):03d}')
    return line, title_text


anim = animation.FuncAnimation(fig, animate, frames = frames, interval = 25, blit = True)

anim.save(filename="animation.mp4")
