import unittest
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.quiver import Quiver
import ridge_analysis as ra
import simulation_ridge_analysis as sra

class PlotOptionsTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_calibration_preserves_sign_and_handles_percentages(self):
        for value,expected in ((.05,150),(-.05,-150),(0,0),('5%',150)):
            self.assertAlmostEqual(ra._objective_field_mT(value),expected)
        self.assertAlmostEqual(ra._objective_field_mT(5,objective_as_percent=False),150)
        self.assertAlmostEqual(ra._objective_field_mT(.05,mT_per_percent=40),200)
        self.assertIsNone(ra._objective_field_mT(None))
        self.assertIsNone(ra._objective_field_mT(float('nan')))
        with self.assertRaises(ValueError):ra._objective_field_mT(.05,mT_per_percent=0)

    def test_simulation_frame_field_conversion(self):
        self.assertEqual(ra._simulation_frame_field_mT(0), 200)
        self.assertEqual(ra._simulation_frame_field_mT(160), 240)
        self.assertEqual(ra._simulation_frame_field_mT(166), 241.5)
        self.assertEqual(ra._simulation_frame_field_mT(200), 250)
        self.assertEqual(ra._simulation_frame_field_mT(160, start_mT=180, sweep_mT=80, n_frames=320), 220)
        with self.assertRaises(ValueError):
            ra._simulation_frame_field_mT(1, n_frames=0)

    def test_title_conversion_and_legacy_labels(self):
        record={'json_data':{'metadata':{'obj':.05}},'object':{'type':2}}
        self.assertEqual(ra._object_panel_title(record),'Obj. 5.0% | Type II')
        self.assertEqual(ra._object_panel_title(record,objective_in_mT=True),'150.0 mT | Type II')
        self.assertEqual(ra._object_panel_title(record,objective_unit='mT'),'150.0 mT | Type II')

    def test_quiver_style_overrides_without_mutation(self):
        fig,ax=plt.subplots()
        v=np.ones((12,12))
        display=ra._display_geometry(v.shape,(0,12,0,12),real_space=False,pixel_size=(1,1),origin='lower')
        style=dict(color='black',width=.009,headwidth=5,headlength=6,edgecolor='white',linewidth=.4)
        before=style.copy()
        q=ra._draw_induction_quiver(ax,v,v,np.hypot(v,v),(0,12,0,12),display,style=style)
        self.assertEqual(q.width,.009)
        self.assertEqual(q.headwidth,5)
        np.testing.assert_allclose(q.get_facecolors()[0,:3],[0,0,0])
        np.testing.assert_allclose(q.get_edgecolors()[0,:3],[1,1,1])
        self.assertEqual(style,before)
        original=ra._draw_induction_quiver(ax,v,v,np.hypot(v,v),(0,12,0,12),display)
        self.assertEqual(original.width,.003)
        self.assertEqual(original.headwidth,3.8)
        np.testing.assert_allclose(original.get_facecolors()[0,:3],[1,1,1])

    def test_comparison_field_labels_in_both_layouts_and_disable(self):
        v=np.ones((24,24))
        contour=np.array([[8,8],[16,8],[16,16],[8,16],[8,8]])
        fields={'one':.05,'two':-.04,'three':0}
        def induction(**kwargs):return v,v,np.hypot(v,v)
        def json_data(**kwargs):return {'metadata':{'obj':fields[kwargs['basename']],'pixelsize':[5e-9,5e-9]}}
        def simulation(path,**kwargs):
            frame={'sim1':160,'sim2':166,'sim3':200}[path]
            return dict(Bx=v,By=v,Bmag=np.hypot(v,v),contour=contour,bounds=(0,24,0,24),pixel_size=(5e-9,5e-9),data={},frame=frame)
        with patch.object(ra,'_load_experimental_induction',side_effect=induction), \
             patch.object(ra,'load_ridge_analysis',return_value={'contour_points':contour,'pixel_size':(5e-9,5e-9)}), \
             patch.object(ra,'_load_experimental_json',side_effect=json_data), \
             patch.object(ra,'_experimental_basename_from_mag_path',return_value='one'), \
             patch.object(ra,'_experimental_basename_obj_idx',side_effect=lambda path:(path,None)), \
             patch.object(sra,'simulation_ridge_induction_panel',side_effect=simulation):
            for layout in ('type_rows','dataset_rows'):
                fig,axes=ra.plot_magnetic_induction_type_comparison('one',(12,12),'two','three','sim1','sim2','sim3',layout=layout,show_colorwheel=False,quiver_style={'headwidth':6},simulation_field_mT_by_type={1:100,2:110,3:120})
                labels=[t.get_text() for ax in axes.flat for t in ax.texts if 'mT' in t.get_text()]
                self.assertCountEqual(labels,['150.0 mT','-120.0 mT','0.0 mT','100.0 mT','110.0 mT','120.0 mT'])
                self.assertTrue(all(q.headwidth==6 for ax in axes.flat for q in ax.collections if isinstance(q,Quiver)))
                figure_text=[t for ax in axes.flat for t in ([ax.title, ax.yaxis.label] + list(ax.texts)) if t.get_text()]
                self.assertTrue(all(t.get_fontsize()==8 for t in figure_text))
                expected_width=ra.PRB_SINGLE_COLUMN_IN if layout=='type_rows' else ra.PRB_DOUBLE_COLUMN_IN
                self.assertAlmostEqual(fig.get_size_inches()[0],expected_width)
            fig,axes=ra.plot_magnetic_induction_type_comparison('one',(12,12),'two','three','sim1','sim2','sim3',show_field_labels=False,show_colorwheel=False)
            self.assertFalse(any('mT' in t.get_text() for ax in axes.flat for t in ax.texts))
            fig,axes=ra.plot_magnetic_induction_type_comparison('one',(12,12),'two','three','sim1','sim2','sim3',layout='dataset_rows',show_colorwheel=False)
            simulation_labels=[t.get_text() for ax in axes[1] for t in ax.texts if 'mT' in t.get_text()]
            self.assertEqual(simulation_labels,['240.0 mT','241.5 mT','250.0 mT'])

if __name__=='__main__':unittest.main()
