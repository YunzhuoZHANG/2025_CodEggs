import unittest
import numpy as np
from core import (CFG, YEARS, MONTH_DAYS, THRESHOLDS, classify, check_ids, monthly_sst,
                  bootstrap, display, spawn_counts, annual_class_counts, table_s1)


class Conventions(unittest.TestCase):
    def setUp(self):
        self.data = {k:np.zeros((8,104*365),dtype=int)
                     for k in ('temperature_class','mhw_class','sst_all')}

    def test_dimension(self):
        self.assertEqual(annual_class_counts(self.data).shape,(8,104,5))
        self.data['mhw_class'] = np.zeros((8,365))
        self.assertRaises(ValueError,annual_class_counts,self.data)

    def test_noleap(self):
        self.assertEqual((len(YEARS),MONTH_DAYS.sum(),MONTH_DAYS[1]),(104,365,28))
        self.assertEqual(CFG['calendar'],'noleap')
        self.assertEqual([y for a,b in CFG['periods']+[CFG['tail']] for y in range(a,b+1)],YEARS.tolist())

    def test_event_ids(self):
        check_ids(np.array([0,145],dtype='i4'),(2,))
        for ids in (np.array([0,-111],dtype='i1'), np.array([-1,4],dtype='i4')):
            self.assertRaises(ValueError,check_ids,ids,(2,))

    def test_boundaries(self):
        np.testing.assert_equal(THRESHOLDS,[-.920,1.352,2.119,2.834])
        np.testing.assert_equal(classify(THRESHOLDS),[1,2,3,4])
        np.testing.assert_equal(classify(np.nextafter(THRESHOLDS,-np.inf)),[0,1,2,3])
        self.assertEqual(classify(np.nan),-1)

    def test_spawning(self):
        self.data['mhw_class'][0,[0,31,364,365]]=1
        self.data['temperature_class'][0,:]=4
        np.testing.assert_equal(spawn_counts(self.data,0)[:2],[2,1])

    def test_empty_month(self):
        mean,n=monthly_sst(self.data,1982,2001)
        self.assertTrue(np.isnan(mean).all() and not n.any())

    def test_bootstrap(self):
        self.assertEqual(bootstrap([3,3,3],42),[3,0,3,3])
        self.assertEqual(bootstrap([0,2],12),[1,1,0,2])
        self.assertRaises(ValueError,bootstrap,[1,np.nan],3)

    def test_format_and_peak(self):
        self.assertEqual(display([6.1,0,0,15.2]),'6.1 (0.0-15.2)')
        self.data['temperature_class'][0,-365:]=4
        self.data['mhw_class'][0,-365:]=1
        row=table_s1(self.data)[0]
        self.assertEqual(row['peak_period'],'1982-2001')
        self.assertEqual(row['2082-2085_n'],4)
